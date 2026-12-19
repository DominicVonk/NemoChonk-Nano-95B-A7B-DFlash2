"""Per-category and per-position DFlash2 acceptance evaluation on a held-out Nano JSONL set."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import numpy as np

from loss import (
    build_batch_inputs,
    chunked_lm_head_ce_and_topk,
    compute_accept_len_np,
    evaluate_autoregressive_acceptance,
    make_noise_embedding,
    sample_anchors_np,
)
from model import DFlash2Config, DFlash2DraftModel
from target_io import SplashExtractorClient, TekkenChatEncoder, load_frozen_target_io


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a Splash DFlash2 checkpoint per category and position")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--val-data", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=Path(os.environ.get("NEMOCHONK_MODEL_DIR", "./model")))
    parser.add_argument("--extractor-bin", type=Path, default=Path(os.environ.get("NEMOCHONK_EXTRACTOR", "./splash/build/nemochonk-extract")))
    parser.add_argument("--metallib", type=Path, default=Path(os.environ.get("SPLASH_METALLIB", "./splash/build/splash.metallib")))
    parser.add_argument("--weights", choices=["auto", "original"], default="auto")
    parser.add_argument("--expert-memory-gb", type=int, default=34)
    parser.add_argument("--val-anchors", type=int, default=40)
    args = parser.parse_args()

    enc = TekkenChatEncoder(args.model_dir / "tekken.json")
    tok_emb, lm_head = load_frozen_target_io(args.model_dir)
    model = DFlash2DraftModel(DFlash2Config())
    model.load_splash_checkpoint(args.checkpoint)

    rows = [json.loads(line) for line in args.val_data.open("r", encoding="utf-8") if line.strip()]
    seqs = [
        (r.get("category", "all"), *enc.encode_prompt_response(r["prompt"], r["response"], reasoning=r.get("reasoning"), max_len=1024))
        for r in rows
    ]

    with SplashExtractorClient(
        args.extractor_bin, args.metallib, args.model_dir,
        weights=args.weights, expert_memory_gb=args.expert_memory_gb, max_context=1536, chunk_size=4096, lanes=8,
    ) as ext:
        hs = ext.extract_batch([s[1] for s in seqs])
        by_cat = defaultdict(list)
        all_m = []
        pos_walk_hits = np.zeros(7)
        pos_cnt = np.zeros(7)
        acc4_by_cat = defaultdict(list)

        for idx, ((cat, ids, mask), h) in enumerate(zip(seqs, hs)):
            m = evaluate_autoregressive_acceptance(
                model, ids, mask, h, tok_emb, lm_head, num_anchors=args.val_anchors, chunk_size=128, seed=123 + idx
            )
            by_cat[cat].append(m)
            all_m.append(m)

            rng = np.random.default_rng(123 + idx)
            anchors, keep = sample_anchors_np(mask, 8, args.val_anchors, rng, deterministic=True)
            batch = build_batch_inputs(ids, mask, anchors, keep, 8, 2048, False)
            out = model(
                make_noise_embedding(batch["anchor_tokens"], tok_emb, model.mask_embedding, 8),
                h.reshape(1, len(ids), -1),
                batch["full_position_ids"],
                batch["attn_mask"],
                8,
            )
            ph = out.reshape(len(anchors), 8, -1)[:, 1:, :]
            tgt = batch["target_ids"][:, 1:]
            pm = batch["block_mask"][:, 1:]
            _, unary, topk_ids, _ = chunked_lm_head_ce_and_topk(
                ph.reshape(-1, 3072), lm_head, tgt.reshape(-1),
                (pm / mx.maximum(mx.sum(pm), 1e-8)).reshape(-1), chunk_size=128,
            )
            unary = unary.reshape(len(anchors), 7, -1)
            topk_ids = topk_ids.reshape(len(anchors), 7, -1)
            h_proj = model.candidate_selector.hidden_projection(ph).astype(mx.float32)
            pred = batch["anchor_tokens"]
            walk = []
            for p in range(7):
                g = model.candidate_selector.predecessor_codebook[pred].astype(mx.float32) * h_proj[:, p, :]
                s = model.candidate_selector.successor_codebook[topk_ids[:, p, :]].astype(mx.float32)
                sc = unary[:, p, :] + mx.sum(g[:, None, :] * s, axis=-1)
                pred = mx.take_along_axis(topk_ids[:, p, :], mx.argmax(sc, axis=-1)[:, None], axis=-1)[:, 0]
                walk.append(pred)
            walk = mx.stack(walk, axis=1)
            mx.eval(walk, tgt, pm)
            w_np, t_np, m_np = np.array(walk), np.array(tgt), np.array(pm) > 0.5
            pos_walk_hits += ((w_np == t_np) & m_np).sum(axis=0)
            pos_cnt += m_np.sum(axis=0)
            acc4, _, _ = compute_accept_len_np(w_np[:, :3], t_np[:, :3], m_np[:, :3])
            acc4_by_cat[cat].append(acc4)
            acc4_by_cat["OVERALL"].append(acc4)

        for label, grp in [("OVERALL", all_m)] + [(k, by_cat[k]) for k in sorted(by_cat)]:
            gl = np.mean([x["val_greedy_accept_len"] for x in grp])
            sl = np.mean([x["val_sampled_accept_len"] for x in grp])
            ls = np.mean([x["val_loss"] for x in grp])
            ba = np.mean([x["val_base_acc"] for x in grp])
            sa = np.mean([x["val_selector_acc"] for x in grp])
            rc = np.mean([x["val_candidate_recall"] for x in grp])
            a4 = np.mean(acc4_by_cat[label])
            print(
                f"{label:15s} n={len(grp):2d} | loss={ls:.3f} base_acc={ba:.3f} sel_acc={sa:.3f} "
                f"recall={rc:.3f} | 4row={a4:.3f} 8row_greedy={gl:.3f} 8row_sampled={sl:.3f}"
            )
        print("PER_POS_WALK_ACC (k=1..7):", np.round(pos_walk_hits / np.maximum(pos_cnt, 1), 3).tolist())


if __name__ == "__main__":
    main()
