"""Standalone MLX DFlash2 trainer consuming batched online hidden states from Splash nemochonk-extract."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Optional

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map

from loss import (
    build_batch_inputs,
    compute_accept_len_np,
    dflash2_forward_loss,
    evaluate_autoregressive_acceptance,
    sample_anchors_np,
)
from model import DFlash2Config, DFlash2DraftModel
from target_io import SplashExtractorClient, TekkenChatEncoder, load_frozen_target_io

WORKSPACE = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = Path(os.environ.get("NEMOCHONK_MODEL_DIR", "./model"))
DEFAULT_EXTRACTOR = Path(os.environ.get("NEMOCHONK_EXTRACTOR", str(WORKSPACE / "splash/build/nemochonk-extract")))
DEFAULT_METALLIB = Path(os.environ.get("SPLASH_METALLIB", str(WORKSPACE / "splash/build/splash.metallib")))


def get_pid_rss_gib(pid: int) -> float:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return int(out) / (1024.0 * 1024.0) if out else 0.0
    except Exception:
        return 0.0


def get_self_rss_gib() -> float:
    return get_pid_rss_gib(os.getpid())


def cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_lr_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(warmup_steps, 1))
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def load_jsonl_sequences(
    jsonl_path: Path,
    encoder: TekkenChatEncoder,
    max_len: int,
    block_size: int,
    limit: Optional[int] = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    seqs: list[tuple[np.ndarray, np.ndarray]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "input_ids" in row and "loss_mask" in row:
                ids = np.asarray(row["input_ids"][:max_len], dtype=np.int32)
                mask = np.asarray(row["loss_mask"][:max_len], dtype=np.uint8)
            elif "messages" in row:
                ids, mask = encoder.encode_messages(row["messages"], max_len=max_len)
            else:
                ids, mask = encoder.encode_prompt_response(
                    row["prompt"],
                    row["response"],
                    system=row.get("system"),
                    reasoning=row.get("reasoning"),
                    max_len=max_len,
                )
            if len(ids) >= block_size + 8 and mask[: len(ids) - block_size + 1].sum() >= 8:
                seqs.append((ids, mask))
                if limit is not None and len(seqs) >= limit:
                    break
    return seqs


def make_length_bucketed_batches(
    seqs: list[tuple[np.ndarray, np.ndarray]],
    batch_size: int,
    rng: np.random.Generator,
    mega_mult: int = 16,
) -> list[list[int]]:
    """Shuffle globally, then sort within mega-batches so each 8-lane GPU call has balanced lengths."""
    n = len(seqs)
    perm = rng.permutation(n).tolist()
    mega = batch_size * mega_mult
    batches: list[list[int]] = []
    for start in range(0, n, mega):
        chunk = perm[start : start + mega]
        chunk.sort(key=lambda idx: len(seqs[idx][0]), reverse=True)
        for b in range(0, len(chunk), batch_size):
            grp = chunk[b : b + batch_size]
            if len(grp) == batch_size or n < batch_size:
                batches.append(grp)
    rng.shuffle(batches)
    return batches


def run_validation(
    model: DFlash2DraftModel,
    val_items: list[tuple[np.ndarray, np.ndarray, mx.array]],
    tok_emb: mx.array,
    lm_head: mx.array,
    val_anchors: int,
    chunk_size: int,
    seed: int = 123,
) -> dict[str, float]:
    sums: dict[str, float] = {}
    weights: dict[str, float] = {}
    for idx, (ids, mask, h) in enumerate(val_items):
        m = evaluate_autoregressive_acceptance(
            model=model,
            input_ids_np=ids,
            loss_mask_np=mask,
            hidden_bf16=h,
            tok_embeddings=tok_emb,
            lm_head_weight=lm_head,
            num_anchors=val_anchors,
            temperature=1.0,
            top_p=0.95,
            chunk_size=chunk_size,
            seed=seed + idx,
        )
        if not m:
            continue
        vt = m["valid_tokens"]
        vb = m["valid_blocks"]
        for k, w in [
            ("val_loss", 1.0),
            ("val_base_loss", 1.0),
            ("val_selector_loss", 1.0),
            ("val_base_acc", vt),
            ("val_selector_acc", vt),
            ("val_candidate_recall", vt),
            ("val_base_accept_len", vb),
            ("val_greedy_accept_len", vb),
            ("val_sampled_accept_len", 1.0),
        ]:
            sums[k] = sums.get(k, 0.0) + m[k] * w
            weights[k] = weights.get(k, 0.0) + w
    return {k: sums[k] / max(weights[k], 1e-8) for k in sums}


def write_log(output_dir: Path, summary: dict) -> None:
    tmp = output_dir / "train_log.json.tmp"
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    tmp.replace(output_dir / "train_log.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Batched MLX DFlash2 trainer for NemoChonk-Nano-95B-A7B")
    parser.add_argument("--mode", choices=["train"], default="train")
    parser.add_argument("--data", type=Path, required=True, help="Training JSONL dataset")
    parser.add_argument("--val-data", type=Path, default=None, help="Optional fixed on-policy validation JSONL")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for Splash checkpoint & logs")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--extractor-bin", type=Path, default=DEFAULT_EXTRACTOR)
    parser.add_argument("--metallib", type=Path, default=DEFAULT_METALLIB)
    parser.add_argument("--weights", choices=["auto", "original"], default="auto")
    parser.add_argument("--expert-memory-gb", type=int, default=34)
    parser.add_argument("--lanes", type=int, default=8)
    parser.add_argument("--extract-chunk", type=int, default=4096)
    parser.add_argument("--max-len", type=int, default=1024)
    parser.add_argument("--intermediate-size", type=int, default=6144)
    parser.add_argument("--num-anchors", type=int, default=64)
    parser.add_argument("--val-anchors", type=int, default=40)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--loss-gamma", type=float, default=4.0)
    parser.add_argument("--selector-weight", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=0, help="Override optimizer steps (0 = full epochs)")
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--val-frac", type=float, default=0.02)
    parser.add_argument("--max-val", type=int, default=64)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()

    mx.random.seed(args.seed)
    np_rng = np.random.default_rng(args.seed)
    mx.set_cache_limit(1 * 1024 * 1024 * 1024)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    encoder = TekkenChatEncoder(args.model_dir / "tekken.json")

    t_load = time.perf_counter()
    print(f"[trainer] Loading frozen tok_embeddings + output.weight from {args.model_dir}...", flush=True)
    tok_emb, lm_head = load_frozen_target_io(args.model_dir)
    print(
        f"[trainer] Loaded target I/O in {time.perf_counter() - t_load:.2f}s "
        f"(mlx_active={mx.get_active_memory()/1e9:.2f} GB)",
        flush=True,
    )

    cfg = DFlash2Config(intermediate_size=args.intermediate_size)
    model = DFlash2DraftModel(cfg)
    if args.resume is not None:
        print(f"[trainer] Resuming weights from {args.resume}", flush=True)
        model.load_splash_checkpoint(args.resume)

    master_params = tree_map(lambda p: p.astype(mx.float32), model.trainable_parameters())
    model.update(tree_map(lambda p: p.astype(mx.bfloat16), master_params))
    mx.eval(master_params, model.parameters())
    n_params = sum(p.size for _, p in tree_flatten(master_params))
    print(
        f"[trainer] DFlash2DraftModel ready: {n_params/1e6:.2f}M params "
        f"(chunk={args.chunk_size}, lanes={args.lanes}, grad_accum={args.grad_accum}, lr={args.lr:.2e})",
        flush=True,
    )

    t_tok = time.perf_counter()
    if args.val_data is not None:
        train_seqs = load_jsonl_sequences(args.data, encoder, args.max_len, cfg.block_size)
        val_seqs = load_jsonl_sequences(args.val_data, encoder, args.max_len, cfg.block_size, limit=args.max_val)
    else:
        all_seqs = load_jsonl_sequences(args.data, encoder, args.max_len, cfg.block_size)
        perm = np_rng.permutation(len(all_seqs))
        n_val = min(args.max_val, max(1, int(round(len(all_seqs) * args.val_frac))))
        val_idx = set(perm[:n_val].tolist())
        train_seqs = [all_seqs[i] for i in range(len(all_seqs)) if i not in val_idx]
        val_seqs = [all_seqs[i] for i in range(len(all_seqs)) if i in val_idx]
    total_train_toks = sum(len(s[0]) for s in train_seqs)
    total_resp_toks = sum(int(s[1].sum()) for s in train_seqs)
    print(
        f"[trainer] Tokenized {len(train_seqs)} train ({total_train_toks/1e6:.2f}M tok, {total_resp_toks/1e6:.2f}M resp, "
        f"mean={total_train_toks/max(len(train_seqs),1):.1f}) / {len(val_seqs)} val in {time.perf_counter()-t_tok:.1f}s",
        flush=True,
    )

    optimizer = optim.AdamW(learning_rate=args.lr, betas=[0.9, 0.95], weight_decay=args.weight_decay)

    def loss_fn(mdl, target_hidden, batch):
        return dflash2_forward_loss(
            model=mdl,
            target_hidden=target_hidden,
            batch=batch,
            tok_embeddings=tok_emb,
            lm_head_weight=lm_head,
            loss_decay_gamma=args.loss_gamma,
            selector_loss_weight=args.selector_weight,
            chunk_size=args.chunk_size,
        )

    loss_and_grad_fn = nn.value_and_grad(model, loss_fn)
    history: list[dict] = []

    with SplashExtractorClient(
        extractor_bin=args.extractor_bin,
        metallib_path=args.metallib,
        model_dir=args.model_dir,
        weights=args.weights,
        expert_memory_gb=args.expert_memory_gb,
        max_context=max(args.max_len + 64, 1536),
        chunk_size=args.extract_chunk,
        lanes=args.lanes,
    ) as extractor:
        ext_pid = extractor.proc.pid

        # Extract held-out validation set once in RAM using batched multi-lane extraction
        val_cache: list[tuple[np.ndarray, np.ndarray, mx.array]] = []
        if val_seqs:
            t0 = time.perf_counter()
            for start in range(0, len(val_seqs), args.lanes):
                chunk = val_seqs[start : start + args.lanes]
                hs = extractor.extract_batch([s[0] for s in chunk])
                for (ids, mask), h in zip(chunk, hs):
                    mx.eval(h)
                    val_cache.append((ids, mask, h))
            val_toks = sum(len(x[0]) for x in val_cache)
            val_dt = time.perf_counter() - t0
            print(
                f"[trainer] Extracted {len(val_cache)} val seqs ({val_toks} tok) in {val_dt:.1f}s "
                f"({val_toks/max(val_dt,1e-6):.1f} tok/s, val RAM ~{sum(x[2].nbytes for x in val_cache)/1e6:.1f} MB)",
                flush=True,
            )
            val0 = run_validation(model, val_cache, tok_emb, lm_head, args.val_anchors, args.chunk_size)
            print(
                f"[val step=0] loss={val0['val_loss']:.4f} (base={val0['val_base_loss']:.4f} sel={val0['val_selector_loss']:.4f}) "
                f"base_acc={val0['val_base_acc']:.4f} sel_acc={val0['val_selector_acc']:.4f} "
                f"recall={val0['val_candidate_recall']:.4f} greedy_acc_len={val0['val_greedy_accept_len']:.3f} "
                f"sampled_acc_len={val0['val_sampled_accept_len']:.3f}",
                flush=True,
            )
            history.append({"event": "val", "step": 0, "epoch": 0, **val0})

        steps_per_epoch = max(1, len(train_seqs) // args.grad_accum)
        total_opt_steps = args.max_steps if args.max_steps > 0 else args.epochs * steps_per_epoch
        opt_step = 0
        mx.reset_peak_memory()
        peak_trainer_rss = get_self_rss_gib()
        peak_combined_rss = peak_trainer_rss + get_pid_rss_gib(ext_pid)
        best_val_loss = float("inf")
        best_val_accept = 0.0
        t_train_start = time.perf_counter()
        total_tokens_seen = 0
        extract_time_s = 0.0
        mlx_time_s = 0.0

        def do_eval(cur_epoch: int, cur_step: int) -> None:
            nonlocal best_val_loss, best_val_accept
            if not val_cache:
                return
            vm = run_validation(model, val_cache, tok_emb, lm_head, args.val_anchors, args.chunk_size)
            rec = {"event": "val", "step": cur_step, "epoch": cur_epoch, "elapsed_s": time.perf_counter() - t_train_start, **vm}
            history.append(rec)
            print(
                f"[val step={cur_step}/{total_opt_steps} ep={cur_epoch}] loss={vm['val_loss']:.4f} "
                f"(base={vm['val_base_loss']:.4f} sel={vm['val_selector_loss']:.4f}) "
                f"base_acc={vm['val_base_acc']:.4f} sel_acc={vm['val_selector_acc']:.4f} "
                f"recall={vm['val_candidate_recall']:.4f} greedy_acc_len={vm['val_greedy_accept_len']:.3f} "
                f"sampled_acc_len={vm['val_sampled_accept_len']:.3f}",
                flush=True,
            )
            avg_accept = 0.5 * (vm["val_greedy_accept_len"] + vm["val_sampled_accept_len"])
            improved = avg_accept > best_val_accept + 0.002 or (
                vm["val_loss"] < best_val_loss and avg_accept >= best_val_accept - 0.01
            )
            if vm["val_loss"] < best_val_loss:
                best_val_loss = vm["val_loss"]
            if avg_accept > best_val_accept:
                best_val_accept = avg_accept
            if improved:
                model.save_splash_checkpoint(args.output_dir / "best")
                print(
                    f"[trainer] Saved best checkpoint -> {args.output_dir / 'best'} "
                    f"(val_loss={vm['val_loss']:.4f}, greedy_acc={vm['val_greedy_accept_len']:.3f}, "
                    f"sampled_acc={vm['val_sampled_accept_len']:.3f})",
                    flush=True,
                )
            model.save_splash_checkpoint(args.output_dir / "latest")
            write_log(
                args.output_dir,
                {
                    "status": "running",
                    "step": cur_step,
                    "total_opt_steps": total_opt_steps,
                    "epoch": cur_epoch,
                    "tokens_seen": total_tokens_seen,
                    "elapsed_s": time.perf_counter() - t_train_start,
                    "extract_s": extract_time_s,
                    "mlx_s": mlx_time_s,
                    "best_val_loss": best_val_loss,
                    "best_val_accept": best_val_accept,
                    "mlx_peak_gb": mx.get_peak_memory() / 1e9,
                    "peak_trainer_rss_gib": peak_trainer_rss,
                    "peak_combined_rss_gib": peak_combined_rss,
                    "history": history,
                },
            )

        epoch = 0
        while opt_step < total_opt_steps:
            epoch += 1
            batches = make_length_bucketed_batches(train_seqs, args.grad_accum, np_rng)
            for grp in batches:
                if opt_step >= total_opt_steps:
                    break
                # 1. Batched multi-lane hidden extraction for all sequences in this optimizer step
                t_ext = time.perf_counter()
                grp_seqs = [train_seqs[i] for i in grp]
                grp_hiddens = extractor.extract_batch([s[0] for s in grp_seqs])
                extract_time_s += time.perf_counter() - t_ext
                total_tokens_seen += sum(len(s[0]) for s in grp_seqs)

                # 2. Accumulate BF16 gradients across the extracted batch
                t_mlx = time.perf_counter()
                accum_grads = None
                accum_count = 0
                accum_metrics = {
                    "loss": 0.0,
                    "base_loss": 0.0,
                    "selector_loss": 0.0,
                    "base_correct": 0.0,
                    "sel_correct": 0.0,
                    "recall_hits": 0.0,
                    "valid_tokens": 0.0,
                    "base_accept_sum": 0.0,
                    "sel_accept_sum": 0.0,
                    "valid_blocks": 0.0,
                }
                for (ids, mask), h in zip(grp_seqs, grp_hiddens):
                    anchors_np, keep_np = sample_anchors_np(mask, cfg.block_size, args.num_anchors, np_rng)
                    if len(anchors_np) == 0:
                        continue
                    batch = build_batch_inputs(
                        ids, mask, anchors_np, keep_np, cfg.block_size, cfg.sliding_window, cfg.is_causal
                    )
                    target_hidden = h.reshape(1, len(ids), -1)

                    (loss_val, metrics), grads = loss_and_grad_fn(model, target_hidden, batch)
                    mx.eval(
                        loss_val,
                        metrics["base_loss"],
                        metrics["selector_loss"],
                        metrics["base_top1"],
                        metrics["selected_ids"],
                        metrics["pred_targets"],
                        metrics["pred_mask"],
                        metrics["has_target"],
                        grads,
                    )

                    if accum_grads is None:
                        accum_grads = tree_map(lambda g: g.astype(mx.bfloat16), grads)
                    else:
                        accum_grads = tree_map(lambda a, b: a + b.astype(mx.bfloat16), accum_grads, grads)
                    del grads
                    mx.eval(accum_grads)
                    accum_count += 1

                    m_mask = np.array(metrics["pred_mask"]) > 0.5
                    m_tgt = np.array(metrics["pred_targets"])
                    m_base = np.array(metrics["base_top1"])
                    m_sel = np.array(metrics["selected_ids"])
                    m_hit = np.array(metrics["has_target"]) > 0.5
                    vt = float(m_mask.sum())
                    _, b_acc_sum, vb = compute_accept_len_np(m_base, m_tgt, m_mask)
                    _, s_acc_sum, _ = compute_accept_len_np(m_sel, m_tgt, m_mask)

                    accum_metrics["loss"] += float(loss_val.item())
                    accum_metrics["base_loss"] += float(metrics["base_loss"].item())
                    accum_metrics["selector_loss"] += float(metrics["selector_loss"].item())
                    accum_metrics["base_correct"] += float(((m_base == m_tgt) & m_mask).sum())
                    accum_metrics["sel_correct"] += float(((m_sel == m_tgt) & m_mask).sum())
                    accum_metrics["recall_hits"] += float((m_hit & m_mask).sum())
                    accum_metrics["valid_tokens"] += vt
                    accum_metrics["base_accept_sum"] += b_acc_sum
                    accum_metrics["sel_accept_sum"] += s_acc_sum
                    accum_metrics["valid_blocks"] += float(vb)

                del grp_hiddens
                if accum_count == 0 or accum_grads is None:
                    continue

                inv_acc = mx.array(1.0 / float(accum_count), dtype=mx.float32)
                total_sq = mx.array(0.0, dtype=mx.float32)
                for _, g in tree_flatten(accum_grads):
                    if g is not None:
                        total_sq = total_sq + mx.sum((g.astype(mx.float32) * inv_acc) ** 2)
                grad_norm = mx.sqrt(total_sq)
                scale = (
                    mx.minimum(
                        mx.array(1.0, dtype=mx.float32),
                        mx.array(args.grad_clip, dtype=mx.float32) / (grad_norm + 1e-6),
                    )
                    * inv_acc
                )
                scaled_grads = tree_map(lambda g: (g.astype(mx.float32) * scale), accum_grads)
                accum_grads = None
                lr_now = cosine_lr(opt_step, total_opt_steps, args.lr, args.warmup_steps, args.min_lr_ratio)
                optimizer.learning_rate = lr_now
                master_params = optimizer.apply_gradients(scaled_grads, master_params)
                del scaled_grads
                model.update(tree_map(lambda p: p.astype(mx.bfloat16), master_params))
                mx.eval(master_params, model.parameters(), optimizer.state, grad_norm)
                mlx_time_s += time.perf_counter() - t_mlx

                gn = float(grad_norm.item())
                if not math.isfinite(gn):
                    raise RuntimeError(f"Non-finite gradient norm at step {opt_step}: {gn}")

                opt_step += 1
                tr_rss = get_self_rss_gib()
                ex_rss = get_pid_rss_gib(ext_pid)
                comb_rss = tr_rss + ex_rss
                peak_trainer_rss = max(peak_trainer_rss, tr_rss)
                peak_combined_rss = max(peak_combined_rss, comb_rss)

                if opt_step == 1 or opt_step % args.log_every == 0 or opt_step == total_opt_steps:
                    c = float(accum_count)
                    vt_sum = max(accum_metrics["valid_tokens"], 1.0)
                    vb_sum = max(accum_metrics["valid_blocks"], 1.0)
                    elapsed = time.perf_counter() - t_train_start
                    rec = {
                        "event": "train",
                        "step": opt_step,
                        "epoch": epoch,
                        "lr": lr_now,
                        "loss": accum_metrics["loss"] / c,
                        "base_loss": accum_metrics["base_loss"] / c,
                        "selector_loss": accum_metrics["selector_loss"] / c,
                        "base_acc": accum_metrics["base_correct"] / vt_sum,
                        "sel_acc": accum_metrics["sel_correct"] / vt_sum,
                        "candidate_recall": accum_metrics["recall_hits"] / vt_sum,
                        "base_accept_len": accum_metrics["base_accept_sum"] / vb_sum,
                        "accept_len": accum_metrics["sel_accept_sum"] / vb_sum,
                        "grad_norm": gn,
                        "tokens_seen": total_tokens_seen,
                        "tok_per_s": total_tokens_seen / max(elapsed, 1e-6),
                        "ext_tok_per_s": total_tokens_seen / max(extract_time_s, 1e-6),
                        "mlx_peak_gb": mx.get_peak_memory() / 1e9,
                        "trainer_rss_gib": tr_rss,
                        "extractor_rss_gib": ex_rss,
                        "combined_rss_gib": comb_rss,
                        "elapsed_s": elapsed,
                    }
                    history.append(rec)
                    print(
                        f"[step {opt_step:4d}/{total_opt_steps} ep={epoch}] "
                        f"loss={rec['loss']:.4f} (base={rec['base_loss']:.4f} sel={rec['selector_loss']:.4f}) "
                        f"acc={rec['sel_acc']:.3f} accept={rec['accept_len']:.3f} recall={rec['candidate_recall']:.3f} "
                        f"gnorm={gn:.2f} lr={lr_now:.2e} "
                        f"speed={rec['tok_per_s']:.0f} tok/s (ext={rec['ext_tok_per_s']:.0f}) "
                        f"RAM={tr_rss:.1f}+{ex_rss:.1f}={comb_rss:.1f}GiB",
                        flush=True,
                    )

                if args.eval_every > 0 and opt_step % args.eval_every == 0 and opt_step < total_opt_steps:
                    do_eval(epoch, opt_step)

            # End-of-epoch validation
            do_eval(epoch, opt_step)

        model.save_splash_checkpoint(args.output_dir / "latest")
        summary = {
            "status": "completed",
            "mode": args.mode,
            "total_opt_steps": opt_step,
            "tokens_seen": total_tokens_seen,
            "elapsed_s": time.perf_counter() - t_train_start,
            "extract_s": extract_time_s,
            "mlx_s": mlx_time_s,
            "best_val_loss": best_val_loss,
            "best_val_accept": best_val_accept,
            "mlx_peak_gb": mx.get_peak_memory() / 1e9,
            "peak_trainer_rss_gib": peak_trainer_rss,
            "peak_combined_rss_gib": peak_combined_rss,
            "best_checkpoint": str(args.output_dir / "best"),
            "latest_checkpoint": str(args.output_dir / "latest"),
            "history": history,
        }
        write_log(args.output_dir, summary)
        print(
            f"[trainer] Finished {opt_step} steps ({total_tokens_seen/1e6:.2f}M tok) in {summary['elapsed_s']:.1f}s "
            f"({total_tokens_seen/max(summary['elapsed_s'],1e-6):.0f} tok/s overall, "
            f"ext={total_tokens_seen/max(extract_time_s,1e-6):.0f} tok/s) | "
            f"best_val_loss={best_val_loss:.4f} best_val_accept={best_val_accept:.3f} | "
            f"mlx_peak={summary['mlx_peak_gb']:.2f} GB peak_combined={peak_combined_rss:.2f} GiB",
            flush=True,
        )


if __name__ == "__main__":
    main()
