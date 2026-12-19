"""Regenerate diverse on-policy Nano responses via Splash on port 18090 (8-lane batched)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
import time
import urllib.request
import os
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent
SPLASH_DIR = Path(os.environ.get("SPLASH_DIR", str(WORKSPACE / "splash")))
MODEL_DIR = Path(os.environ.get("NEMOCHONK_MODEL_DIR", "./model"))
MODEL_ID = "mistralai/NemoChonk-Nano-95B-A7B-Preview"


def wait_ready(base: str, proc: subprocess.Popen, timeout_s: int = 180) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"Splash server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{base}/ready", timeout=2) as r:
                if r.status == 200:
                    print(f"[regen] Server READY in {time.perf_counter()-t0:.1f}s", flush=True)
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError("Timed out waiting for Splash server /ready")


def query_one(
    base: str, idx: int, cat: str, prompt: str, max_tokens: int, temperature: float, think: bool = False
) -> dict | None:
    payload = {
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if think:
        payload["reasoning_effort"] = "low"
    if temperature > 0.0:
        payload["top_p"] = 0.95
        payload["seed"] = 10000 + idx
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=data,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=240) as r:
                body = json.loads(r.read())
            msg = body["choices"][0]["message"]
            text = (msg.get("content") or "").strip()
            reasoning = (msg.get("reasoning_content") or "").strip()
            if len(text) + len(reasoning) < 40:
                return None
            u = body.get("usage") or {}
            out = {
                "idx": idx,
                "category": cat,
                "prompt": prompt,
                "response": text,
                "prompt_tokens": int(u.get("prompt_tokens", 0)),
                "completion_tokens": int(u.get("completion_tokens", 0)),
                "temperature": temperature,
            }
            if reasoning:
                out["reasoning"] = reasoning
            return out
        except Exception as e:
            if attempt == 3:
                print(f"[regen] WARN idx={idx} failed after 4 attempts: {e}", flush=True)
                return None
            time.sleep(1.5 * (attempt + 1))
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="On-policy Nano response regeneration via Splash")
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=3200)
    parser.add_argument("--max-tokens", type=int, default=448)
    parser.add_argument("--port", type=int, default=18090)
    parser.add_argument("--lanes", type=int, default=8)
    parser.add_argument("--expert-memory", type=str, default="34G")
    parser.add_argument("--max-memory", type=str, default="48G")
    parser.add_argument("--sampled-frac", type=float, default=0.35, help="Fraction of prompts sampled at T=0.7 vs T=0.0")
    args = parser.parse_args()

    prompts: list[tuple[int, str, str]] = []
    with args.prompts.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= args.limit:
                break
            row = json.loads(line)
            prompts.append((idx, row.get("category", "general"), row["prompt"]))

    done_idxs: set[int] = set()
    if args.output.exists():
        with args.output.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done_idxs.add(int(json.loads(line)["idx"]))
                except Exception:
                    pass
    todo = [p for p in prompts if p[0] not in done_idxs]
    print(f"[regen] Total={len(prompts)}, already_done={len(done_idxs)}, remaining={len(todo)}", flush=True)
    if not todo:
        return

    base = f"http://127.0.0.1:{args.port}"
    log_path = args.output.with_suffix(".server.log")
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            "./splash",
            "serve",
            "--model",
            MODEL_ID,
            "--model-dir",
            str(MODEL_DIR),
            "--offline",
            "--language-only",
            "--weights",
            "auto",
            "--expert-memory",
            args.expert_memory,
            "--max-memory",
            args.max_memory,
            "--max-context",
            "4096",
            "--max-concurrent-requests",
            str(args.lanes),
            "--port",
            str(args.port),
        ],
        cwd=str(SPLASH_DIR),
        stdout=log_f,
        stderr=subprocess.STDOUT,
    )
    try:
        wait_ready(base, proc)
        t0 = time.perf_counter()
        completed = 0
        total_gen_toks = 0
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("a", encoding="utf-8") as out_f:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.lanes) as ex:
                # Keep bounded in-flight queue to avoid socket backlog
                it = iter(todo)
                in_flight: dict[concurrent.futures.Future, int] = {}

                def submit_next() -> bool:
                    try:
                        idx, cat, pr = next(it)
                    except StopIteration:
                        return False
                    temp = 0.7 if (idx % 20) < int(round(20 * args.sampled_frac)) else 0.0
                    think = (idx % 5) == 0
                    fut = ex.submit(query_one, base, idx, cat, pr, args.max_tokens, temp, think)
                    in_flight[fut] = idx
                    return True

                for _ in range(args.lanes * 2):
                    if not submit_next():
                        break

                while in_flight:
                    done, _ = concurrent.futures.wait(in_flight, return_when=concurrent.futures.FIRST_COMPLETED)
                    for fut in done:
                        in_flight.pop(fut)
                        res = fut.result()
                        if res is not None:
                            out_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                            out_f.flush()
                            completed += 1
                            total_gen_toks += res["completion_tokens"]
                            if completed % 50 == 0 or completed == len(todo):
                                dt = time.perf_counter() - t0
                                print(
                                    f"[regen] {completed + len(done_idxs)}/{len(prompts)} "
                                    f"(+{completed} in {dt:.0f}s | {total_gen_toks/max(dt,1e-6):.1f} gen tok/s | "
                                    f"{completed/max(dt/3600.0,1e-6):.0f} seq/hr)",
                                    flush=True,
                                )
                        submit_next()
        dt = time.perf_counter() - t0
        print(
            f"[regen] DONE +{completed} responses ({total_gen_toks} gen tok) in {dt:.1f}s "
            f"({total_gen_toks/max(dt,1e-6):.1f} agg tok/s)",
            flush=True,
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_f.close()


if __name__ == "__main__":
    main()
