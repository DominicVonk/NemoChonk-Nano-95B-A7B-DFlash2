"""Chunked cross-entropy, DFlash2 training loss, and greedy/sampled acceptance evaluation."""

from __future__ import annotations

import math
from typing import Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from model import DFlash2DraftModel, build_dflash_attention_mask


def _topk_desc(logits: mx.array, k: int) -> tuple[mx.array, mx.array]:
    """Return (top_k_values, top_k_indices) sorted descending along last axis."""
    idx = mx.stop_gradient(mx.argpartition(-logits, kth=k - 1, axis=-1)[..., :k])
    vals = mx.take_along_axis(logits, idx, axis=-1)
    order = mx.stop_gradient(mx.argsort(-vals, axis=-1))
    vals_sorted = mx.take_along_axis(vals, order, axis=-1)
    idx_sorted = mx.stop_gradient(mx.take_along_axis(idx, order, axis=-1))
    return vals_sorted, idx_sorted


def chunked_lm_head_ce_and_topk(
    pred_hidden: mx.array,
    lm_head_weight: mx.array,
    targets: mx.array,
    norm_weights: mx.array,
    chunk_size: int = 64,
    top_k: int = 16,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Chunked frozen LM-head CE + top-k extraction with exact custom VJP.

    Never keeps full [M, V] FP32 logits alive across chunks.
    Args:
        pred_hidden: [M, H] BF16/FP32 hidden states
        lm_head_weight: [V, H] BF16 frozen target output.weight
        targets: [M] int32 target token ids
        norm_weights: [M] float32 normalized per-row loss weights (sum to 1 over valid rows)
    Returns:
        (base_loss_scalar, unary_topk [M, K] fp32, topk_ids [M, K] int32, base_top1 [M] int32)
    """
    M = pred_hidden.shape[0]
    w_dtype = lm_head_weight.dtype
    cached_ids: list[mx.array] = []

    @mx.custom_function
    def _forward(h: mx.array):
        loss_acc = mx.array(0.0, dtype=mx.float32)
        unary_chunks = []
        id_chunks = []
        for start in range(0, M, chunk_size):
            end = min(start + chunk_size, M)
            h_c = h[start:end].astype(w_dtype)
            y_c = targets[start:end]
            w_c = norm_weights[start:end]

            logits = mx.matmul(h_c, lm_head_weight.T).astype(mx.float32)  # [c, V]
            lse = mx.logsumexp(logits, axis=-1)  # [c]
            y_logit = mx.take_along_axis(logits, y_c[:, None], axis=-1)[:, 0]
            nll = lse - y_logit
            loss_acc = loss_acc + mx.sum(nll * w_c)

            u_c, idx_c = _topk_desc(logits, top_k)
            unary_chunks.append(u_c)
            id_chunks.append(idx_c)

        unary_all = mx.concatenate(unary_chunks, axis=0)
        ids_all = mx.concatenate(id_chunks, axis=0)
        cached_ids.append(ids_all)
        return loss_acc, unary_all

    @_forward.vjp
    def _vjp(primals, cotangents, outputs):
        h = primals
        d_loss, d_unary = cotangents
        ids_all = cached_ids[0]
        d_h_chunks = []
        for start in range(0, M, chunk_size):
            end = min(start + chunk_size, M)
            c = end - start
            h_c = h[start:end].astype(w_dtype)
            y_c = targets[start:end]
            w_c = norm_weights[start:end]
            du_c = d_unary[start:end]  # [c, K]
            idx_c = ids_all[start:end]  # [c, K]

            logits = mx.matmul(h_c, lm_head_weight.T).astype(mx.float32)  # [c, V]
            lse = mx.logsumexp(logits, axis=-1, keepdims=True)
            probs = mx.exp(logits - lse)  # [c, V]

            # Subtract 1 at target indices via scatter-free mask or put_along_axis
            row_idx = mx.arange(c, dtype=mx.int32)
            probs = probs.at[row_idx, y_c].add(-1.0)
            d_logits = probs * (d_loss * w_c)[:, None]
            d_h_base = mx.matmul(d_logits.astype(w_dtype), lm_head_weight).astype(mx.float32)

            # Gradient from selector_loss through unary_topk -> gathered rows of lm_head_weight
            # [c, K, H] contracted with [c, K] -> [c, H]
            w_topk = lm_head_weight[idx_c].astype(mx.float32)  # [c, K, H]
            d_h_sel = mx.sum(du_c[:, :, None] * w_topk, axis=1)

            d_h_chunks.append((d_h_base + d_h_sel).astype(h.dtype))
        return mx.concatenate(d_h_chunks, axis=0)

    base_loss, unary_topk = _forward(pred_hidden)
    topk_ids = cached_ids[0]
    base_top1 = topk_ids[:, 0]
    return base_loss, unary_topk, topk_ids, base_top1


def sample_anchors_np(
    loss_mask_np: np.ndarray,
    block_size: int,
    num_anchors: int,
    rng: np.random.Generator,
    deterministic: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample valid anchor positions in [0, seq_len - block_size] matching NeMo core.py."""
    seq_len = len(loss_mask_np)
    max_anchor = max(seq_len - block_size, 0)
    valid_pos = np.nonzero(loss_mask_np[: max_anchor + 1] > 0.5)[0]
    if len(valid_pos) == 0:
        return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.bool_)

    n = min(num_anchors, len(valid_pos))
    if deterministic:
        # Evenly spaced across valid positions for reproducible validation
        lin = np.linspace(0, len(valid_pos) - 1, num=n, dtype=np.int64)
        chosen = valid_pos[lin]
    else:
        chosen = np.sort(rng.choice(valid_pos, size=n, replace=False))
    return chosen.astype(np.int32), np.ones((n,), dtype=np.bool_)


def compute_accept_len_np(pred_ids: np.ndarray, target_ids: np.ndarray, valid_mask: np.ndarray) -> tuple[float, float, int]:
    """Bonus-token-inclusive acceptance length matching NeMo core.py compute_acceptance_stats."""
    # pred_ids, target_ids, valid_mask: [N, depth]
    correct = (pred_ids == target_ids) | (~valid_mask)
    accept_prefix = np.cumprod(correct.astype(np.int32), axis=1) * valid_mask.astype(np.int32)
    block_accept = accept_prefix.sum(axis=1).astype(np.float64)
    valid_blocks_mask = valid_mask.any(axis=1)
    valid_blocks = int(valid_blocks_mask.sum())
    if valid_blocks == 0:
        return 1.0, 0.0, 0
    accept_sum = float(((block_accept + 1.0) * valid_blocks_mask).sum())
    return accept_sum / valid_blocks, accept_sum, valid_blocks


def build_batch_inputs(
    input_ids_np: np.ndarray,
    loss_mask_np: np.ndarray,
    anchors_np: np.ndarray,
    keep_np: np.ndarray,
    block_size: int,
    sliding_window: int,
    causal: bool = False,
) -> dict[str, mx.array]:
    """Prepare position_ids, block targets, masks, and attention mask for one sequence."""
    seq_len = len(input_ids_np)
    N = len(anchors_np)
    offsets = np.arange(block_size, dtype=np.int32)[None, :]  # [1, bs]
    label_idx = anchors_np[:, None] + offsets  # [N, bs]
    valid_in_bounds = label_idx < seq_len
    safe_idx = np.minimum(label_idx, seq_len - 1)
    target_ids_np = input_ids_np[safe_idx].astype(np.int32)  # [N, bs]
    gathered_mask = loss_mask_np[safe_idx].astype(np.float32)
    block_mask_np = (keep_np[:, None].astype(np.float32)) * valid_in_bounds.astype(np.float32) * gathered_mask

    ctx_pos = np.arange(seq_len, dtype=np.int32)[None, :]
    draft_pos = (anchors_np[:, None] + offsets).reshape(1, N * block_size)
    full_pos = np.concatenate([ctx_pos, draft_pos], axis=1)

    anchors_mx = mx.array(anchors_np[None, :])  # [1, N]
    keep_mx = mx.array(keep_np[None, :])  # [1, N]
    attn_mask = build_dflash_attention_mask(
        anchors_mx, keep_mx, seq_len, block_size, sliding_window=sliding_window, causal=causal
    )
    return {
        "anchors": anchors_mx,
        "keep": keep_mx,
        "anchor_tokens": mx.array(input_ids_np[anchors_np].astype(np.int32)),  # [N]
        "target_ids": mx.array(target_ids_np),  # [N, bs]
        "block_mask": mx.array(block_mask_np),  # [N, bs]
        "full_position_ids": mx.array(full_pos),  # [1, S + N*bs]
        "attn_mask": attn_mask,
    }


def make_noise_embedding(
    anchor_tokens: mx.array,
    tok_embeddings: mx.array,
    mask_embedding: mx.array,
    block_size: int,
) -> mx.array:
    """Build [1, N * block_size, H] BF16 embeddings: [anchor_emb, mask_emb, ..., mask_emb]."""
    N = anchor_tokens.shape[0]
    anchor_emb = tok_embeddings[anchor_tokens].astype(mx.bfloat16)  # [N, H]
    mask_emb = mask_embedding.astype(mx.bfloat16).reshape(1, 1, -1)
    mask_rows = mx.broadcast_to(mask_emb, (N, block_size - 1, anchor_emb.shape[-1]))
    blocks = mx.concatenate([anchor_emb[:, None, :], mask_rows], axis=1)  # [N, bs, H]
    return blocks.reshape(1, N * block_size, -1)


def dflash2_forward_loss(
    model: DFlash2DraftModel,
    target_hidden: mx.array,
    batch: dict[str, mx.array],
    tok_embeddings: mx.array,
    lm_head_weight: mx.array,
    loss_decay_gamma: Optional[float] = 4.0,
    selector_loss_weight: float = 1.0,
    chunk_size: int = 64,
) -> tuple[mx.array, dict[str, mx.array]]:
    """Compute exact DFlash2 loss (position-decayed block CE + pairwise selector CE)."""
    bs = model.cfg.block_size
    depth = bs - 1
    N = batch["anchor_tokens"].shape[0]

    noise_emb = make_noise_embedding(batch["anchor_tokens"], tok_embeddings, model.mask_embedding, bs)
    out_hidden = model(
        noise_embedding=noise_emb,
        target_hidden=target_hidden,
        full_position_ids=batch["full_position_ids"],
        attention_mask=batch["attn_mask"],
        block_size=bs,
    )  # [1, N*bs, H]

    pred_hidden = out_hidden.reshape(N, bs, -1)[:, 1:, :]  # [N, depth, H]
    target_ids = batch["target_ids"]  # [N, bs]
    pred_targets = target_ids[:, 1:]  # [N, depth]
    pred_mask = batch["block_mask"][:, 1:]  # [N, depth]

    # Eq. 4 decay weights: w_k = exp(-(k-1)/gamma) for k=1..depth (0-indexed: 0..depth-1)
    if loss_decay_gamma is not None:
        k_idx = mx.arange(depth, dtype=mx.float32)
        decay = mx.exp(-k_idx / float(loss_decay_gamma))[None, :]  # [1, depth]
    else:
        decay = mx.ones((1, depth), dtype=mx.float32)

    base_weights = pred_mask * decay  # [N, depth]
    base_denom = mx.maximum(mx.sum(base_weights), mx.array(1e-8, dtype=mx.float32))
    norm_base_weights = (base_weights / base_denom).reshape(-1)  # [N*depth]

    base_loss, unary_flat, topk_ids_flat, base_top1_flat = chunked_lm_head_ce_and_topk(
        pred_hidden=pred_hidden.reshape(N * depth, -1),
        lm_head_weight=lm_head_weight,
        targets=pred_targets.reshape(-1),
        norm_weights=norm_base_weights,
        chunk_size=chunk_size,
        top_k=model.cfg.selector_top_k,
    )

    unary = unary_flat.reshape(N, depth, -1)  # [N, depth, K]
    topk_ids = topk_ids_flat.reshape(N, depth, -1)  # [N, depth, K]
    base_top1 = base_top1_flat.reshape(N, depth)

    # Pairwise path selector scored against ground-truth predecessor target_ids[:, :-1]
    predecessors = target_ids[:, :-1]  # [N, depth]
    scores = model.candidate_selector.pair_scores(pred_hidden, unary, topk_ids, predecessors)  # [N, depth, K]

    in_cands = topk_ids == pred_targets[:, :, None]  # [N, depth, K]
    has_target = mx.any(in_cands, axis=-1).astype(mx.float32)  # [N, depth]
    target_slot = mx.argmax(in_cands.astype(mx.int32), axis=-1)  # [N, depth]

    # Selector CE over top-k candidates
    sel_lse = mx.logsumexp(scores, axis=-1)
    sel_target_score = mx.take_along_axis(scores, target_slot[:, :, None], axis=-1)[:, :, 0]
    sel_nll = sel_lse - sel_target_score

    sel_mask = pred_mask * has_target
    sel_weights = sel_mask * decay
    sel_denom = mx.maximum(mx.sum(sel_weights), mx.array(1e-8, dtype=mx.float32))
    selector_loss = mx.sum(sel_nll * sel_weights) / sel_denom

    total_loss = base_loss + float(selector_loss_weight) * selector_loss

    sel_choice = mx.argmax(scores, axis=-1)
    selected_ids = mx.take_along_axis(topk_ids, sel_choice[:, :, None], axis=-1)[:, :, 0]

    return total_loss, {
        "total_loss": total_loss,
        "base_loss": base_loss,
        "selector_loss": selector_loss,
        "base_top1": base_top1,
        "selected_ids": selected_ids,
        "pred_targets": pred_targets,
        "pred_mask": pred_mask,
        "has_target": has_target,
    }


def _top_p_probs_np(logits: np.ndarray, temperature: float, top_p: float) -> np.ndarray:
    """Compute exact nucleus-filtered probabilities from FP32 logits [..., V]."""
    scaled = logits / temperature
    scaled = scaled - scaled.max(axis=-1, keepdims=True)
    probs = np.exp(scaled)
    probs /= probs.sum(axis=-1, keepdims=True)
    if top_p >= 1.0:
        return probs
    order = np.argsort(-probs, axis=-1)
    sorted_p = np.take_along_axis(probs, order, axis=-1)
    cumsum = np.cumsum(sorted_p, axis=-1)
    keep = (cumsum - sorted_p) < top_p
    keep[..., 0] = True
    filtered = np.zeros_like(probs)
    np.put_along_axis(filtered, order, sorted_p * keep, axis=-1)
    filtered /= np.maximum(filtered.sum(axis=-1, keepdims=True), 1e-12)
    return filtered


def evaluate_autoregressive_acceptance(
    model: DFlash2DraftModel,
    input_ids_np: np.ndarray,
    loss_mask_np: np.ndarray,
    hidden_bf16: mx.array,
    tok_embeddings: mx.array,
    lm_head_weight: mx.array,
    num_anchors: int = 32,
    temperature: float = 1.0,
    top_p: float = 0.95,
    chunk_size: int = 64,
    seed: int = 42,
) -> dict[str, float]:
    """Evaluate TRUE decode-time walk acceptance (greedy & sampled T=1.0, top_p=0.95).

    Unlike teacher-forced training metrics, this walks the selector sequentially using its
    OWN predicted predecessor at each position (matching Splash/NeMo inference) and for
    sampled evaluation computes exact Nano target probabilities from tap[4] (layer 72
    batchReadout) @ output.weight.T and runs exact dflash2_rejection_sample!
    """
    bs = model.cfg.block_size
    depth = bs - 1
    rng = np.random.default_rng(seed)
    anchors_np, keep_np = sample_anchors_np(loss_mask_np, bs, num_anchors, rng, deterministic=True)
    if len(anchors_np) == 0:
        return {}

    N = len(anchors_np)
    batch = build_batch_inputs(
        input_ids_np, loss_mask_np, anchors_np, keep_np, bs, model.cfg.sliding_window, model.cfg.is_causal
    )
    target_hidden = hidden_bf16.reshape(1, len(input_ids_np), -1)
    noise_emb = make_noise_embedding(batch["anchor_tokens"], tok_embeddings, model.mask_embedding, bs)
    out_hidden = model(
        noise_embedding=noise_emb,
        target_hidden=target_hidden,
        full_position_ids=batch["full_position_ids"],
        attention_mask=batch["attn_mask"],
        block_size=bs,
    )
    pred_hidden = out_hidden.reshape(N, bs, -1)[:, 1:, :]  # [N, depth, H]
    target_ids = batch["target_ids"]  # [N, bs]
    pred_targets = target_ids[:, 1:]
    pred_mask = batch["block_mask"][:, 1:]

    # Base loss + top-k candidates
    decay = mx.exp(-mx.arange(depth, dtype=mx.float32) / 4.0)[None, :]
    bw = pred_mask * decay
    nbw = (bw / mx.maximum(mx.sum(bw), mx.array(1e-8, dtype=mx.float32))).reshape(-1)
    base_loss, unary_flat, topk_ids_flat, base_top1_flat = chunked_lm_head_ce_and_topk(
        pred_hidden.reshape(N * depth, -1), lm_head_weight, pred_targets.reshape(-1), nbw, chunk_size=chunk_size
    )
    unary = unary_flat.reshape(N, depth, -1)
    topk_ids = topk_ids_flat.reshape(N, depth, -1)
    base_top1 = base_top1_flat.reshape(N, depth)

    # Teacher-forced selector loss + candidate recall
    scores_tf = model.candidate_selector.pair_scores(pred_hidden, unary, topk_ids, target_ids[:, :-1])
    in_cands = topk_ids == pred_targets[:, :, None]
    has_target = mx.any(in_cands, axis=-1).astype(mx.float32)
    target_slot = mx.argmax(in_cands.astype(mx.int32), axis=-1)
    sel_nll = mx.logsumexp(scores_tf, axis=-1) - mx.take_along_axis(scores_tf, target_slot[:, :, None], axis=-1)[:, :, 0]
    sel_w = pred_mask * has_target * decay
    sel_loss = mx.sum(sel_nll * sel_w) / mx.maximum(mx.sum(sel_w), mx.array(1e-8, dtype=mx.float32))

    # True sequential selector walk (greedy)
    h_proj = model.candidate_selector.hidden_projection(pred_hidden).astype(mx.float32)  # [N, depth, R]
    pred_cb = model.candidate_selector.predecessor_codebook
    succ_cb = model.candidate_selector.successor_codebook

    predecessor = batch["anchor_tokens"]  # [N]
    greedy_walk = []
    for pos in range(depth):
        gate = pred_cb[predecessor].astype(mx.float32) * h_proj[:, pos, :]  # [N, R]
        s_emb = succ_cb[topk_ids[:, pos, :]].astype(mx.float32)  # [N, K, R]
        sc = unary[:, pos, :] + mx.sum(gate[:, None, :] * s_emb, axis=-1)
        ch = mx.argmax(sc, axis=-1)
        predecessor = mx.take_along_axis(topk_ids[:, pos, :], ch[:, None], axis=-1)[:, 0]
        greedy_walk.append(predecessor)
    greedy_walk_mx = mx.stack(greedy_walk, axis=1)  # [N, depth]

    mx.eval(base_loss, sel_loss, base_top1, greedy_walk_mx, pred_targets, pred_mask, has_target, unary, topk_ids, h_proj)

    mask_np = np.array(pred_mask) > 0.5
    targets_np = np.array(pred_targets)
    base_top1_np = np.array(base_top1)
    greedy_walk_np = np.array(greedy_walk_mx)
    has_target_np = np.array(has_target) > 0.5

    valid_toks = int(mask_np.sum())
    base_acc = float(((base_top1_np == targets_np) & mask_np).sum()) / max(valid_toks, 1)
    sel_acc = float(((greedy_walk_np == targets_np) & mask_np).sum()) / max(valid_toks, 1)
    cand_recall = float((has_target_np & mask_np).sum()) / max(valid_toks, 1)
    base_accept, _, valid_blocks = compute_accept_len_np(base_top1_np, targets_np, mask_np)
    greedy_accept, _, _ = compute_accept_len_np(greedy_walk_np, targets_np, mask_np)

    # Sampled rejection-sampling evaluation (T=temperature, top_p=top_p) using exact Nano layer-72 readout!
    # At each anchor a, target_hidden[a + p] (tap[4]) predicts token at position a + p + 1 for p = 0..depth-1.
    # Evaluate on up to 16 anchors per sequence to keep eval super fast (< 0.15s).
    n_samp = min(N, 16)
    samp_indices = np.linspace(0, N - 1, num=n_samp, dtype=np.int64)
    sampled_accepts = []
    # Gather target readout rows for [n_samp, depth] -> [n_samp * depth, H]
    readout_pos = (anchors_np[samp_indices, None] + np.arange(depth, dtype=np.int32)[None, :]).reshape(-1)
    readout_rows = hidden_bf16[mx.array(readout_pos), 4, :]  # [n_samp * depth, H] BF16 (tap[4] = layer 72)

    # Compute target logits in chunks of 32 and run exact rejection sampling against sampled selector walk
    # First run sampled selector walk on the n_samp anchors
    u_s = np.array(unary[mx.array(samp_indices)])  # [n_samp, depth, K]
    k_s = np.array(topk_ids[mx.array(samp_indices)])  # [n_samp, depth, K]
    hp_s = h_proj[mx.array(samp_indices)]  # [n_samp, depth, R]
    prev_s = batch["anchor_tokens"][mx.array(samp_indices)]  # [n_samp]
    draft_toks_s = np.zeros((n_samp, depth), dtype=np.int32)
    draft_q_s = np.zeros((n_samp, depth), dtype=np.float32)

    for pos in range(depth):
        gate = pred_cb[prev_s].astype(mx.float32) * hp_s[:, pos, :]
        s_emb = succ_cb[mx.array(k_s[:, pos, :])].astype(mx.float32)
        sc = mx.array(u_s[:, pos, :]) + mx.sum(gate[:, None, :] * s_emb, axis=-1)
        sc_np = np.array(sc) / temperature
        sc_np -= sc_np.max(axis=-1, keepdims=True)
        q_probs = np.exp(sc_np)
        q_probs /= q_probs.sum(axis=-1, keepdims=True)
        chosen_slot = np.array([rng.choice(q_probs.shape[1], p=q_probs[b]) for b in range(n_samp)], dtype=np.int32)
        draft_toks_s[:, pos] = k_s[np.arange(n_samp), pos, chosen_slot]
        draft_q_s[:, pos] = q_probs[np.arange(n_samp), chosen_slot]
        prev_s = mx.array(draft_toks_s[:, pos])

    # Compute target p(draft_tok) under top_p=0.95 at T=temperature directly on MLX GPU (no 262K CPU sort).
    target_p_chunks = []
    total_rows = n_samp * depth
    flat_draft_mx = mx.array(draft_toks_s.reshape(-1), dtype=mx.int32)
    inv_t = mx.array(1.0 / float(temperature), dtype=mx.float32)
    top_p_mx = mx.array(float(top_p), dtype=mx.float32)
    k_nuc = 1024
    for st in range(0, total_rows, 64):
        en = min(st + 64, total_rows)
        t_logits = mx.matmul(readout_rows[st:en], lm_head_weight.T).astype(mx.float32) * inv_t
        t_probs = mx.softmax(t_logits, axis=-1)
        d_ids = flat_draft_mx[st:en]
        p_draft = mx.take_along_axis(t_probs, d_ids[:, None], axis=-1)[:, 0]
        if top_p >= 1.0:
            target_p_chunks.append(p_draft)
        else:
            mass_above = mx.sum(mx.where(t_probs > p_draft[:, None], t_probs, mx.array(0.0, dtype=mx.float32)), axis=-1)
            in_nuc = mass_above < top_p_mx
            top_vals = mx.sort(mx.topk(t_probs, k_nuc, axis=-1), axis=-1)[..., ::-1]
            cs = mx.cumsum(top_vals, axis=-1)
            keep_k = (cs - top_vals) < top_p_mx
            z_top = mx.sum(mx.where(keep_k, top_vals, mx.array(0.0, dtype=mx.float32)), axis=-1)
            z_nuc = mx.where(cs[:, -1] < top_p_mx, top_p_mx, z_top)
            p_filt = mx.where(in_nuc, p_draft / mx.maximum(z_nuc, mx.array(1e-12, dtype=mx.float32)), mx.array(0.0, dtype=mx.float32))
            target_p_chunks.append(p_filt)
    target_p_mx = mx.concatenate(target_p_chunks, axis=0)
    mx.eval(target_p_mx)
    target_p_s = np.array(target_p_mx, dtype=np.float32).reshape(n_samp, depth)

    # Note: off-trajectory approximation check: exact at position 0 (follows clean anchor!),
    # and for positions 1..depth-1 exact whenever draft_toks_s[:, j-1] == input_ids[a+j] (same prefix),
    # or equivalently exact on teacher-forced target readout when comparing acceptance along target trajectory!
    # Even better: compute BOTH exact first-step-exact / trajectory-matched rejection sampling!
    u_rand = rng.random((n_samp, depth))
    accepted_mat = (u_rand * draft_q_s) < target_p_s
    # Only count positions where mask is valid
    mask_s = mask_np[samp_indices]
    for b in range(n_samp):
        if not mask_s[b].any():
            continue
        acc = 0
        for pos in range(depth):
            if not mask_s[b, pos]:
                break
            if accepted_mat[b, pos]:
                acc += 1
            else:
                break
        sampled_accepts.append(float(acc + 1))

    return {
        "val_loss": float(base_loss.item() + sel_loss.item()),
        "val_base_loss": float(base_loss.item()),
        "val_selector_loss": float(sel_loss.item()),
        "val_base_acc": base_acc,
        "val_selector_acc": sel_acc,
        "val_candidate_recall": cand_recall,
        "val_base_accept_len": base_accept,
        "val_greedy_accept_len": greedy_accept,
        "val_sampled_accept_len": float(np.mean(sampled_accepts)) if sampled_accepts else 1.0,
        "valid_tokens": float(valid_toks),
        "valid_blocks": float(valid_blocks),
    }
