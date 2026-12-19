"""Stream balanced coding, multi-turn chat, and reasoning corpora directly into compact JSONL files."""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path

import requests

DATA_DIR = Path(__file__).resolve().parent / "data"


def clean_math_solution(text: str) -> str:
    text = text.replace("<llm-code>\n", "```python\n").replace("<llm-code>", "```python\n")
    text = text.replace("\n</llm-code>", "\n```").replace("</llm-code>", "\n```")
    text = re.sub(r"<llm-code-output>.*?</llm-code-output>", "", text, flags=re.S)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def stream_jsonl(url: str, max_lines: int = 80000):
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        for idx, raw in enumerate(r.iter_lines(decode_unicode=True)):
            if idx >= max_lines:
                break
            if not raw:
                continue
            try:
                yield json.loads(raw)
            except Exception:
                continue


def split_pilot() -> None:
    src = DATA_DIR / "pilot_regen.jsonl"
    by_cat: dict[str, list[dict]] = defaultdict(list)
    with src.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            by_cat[row.get("category", "other")].append(row)

    rng = random.Random(42)
    val_rows: list[dict] = []
    train_rows: list[dict] = []
    for cat in sorted(by_cat):
        items = by_cat[cat]
        rng.shuffle(items)
        val_rows.extend(items[:12])
        train_rows.extend(items[12:])

    with (DATA_DIR / "val_nano.jsonl").open("w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (DATA_DIR / "train_nano_seed.jsonl").open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[corpus] Split pilot_regen -> val_nano={len(val_rows)}, train_nano_seed={len(train_rows)}", flush=True)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    split_pilot()

    seen_prompts: set[str] = set()
    # Reserve val prompts so there is zero leakage
    with (DATA_DIR / "val_nano.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            p = json.loads(line).get("prompt", "").strip().lower()[:160]
            if p:
                seen_prompts.add(p)

    stage1: list[dict] = []
    stage2_prompts: list[dict] = []

    def add_pair(cat: str, prompt: str, response: str, target_s1: int, target_s2: int, counts: dict[str, int]) -> bool:
        prompt = prompt.strip()
        response = response.strip()
        if len(prompt) < 25 or len(prompt) > 1600 or len(response) < 160 or len(response) > 3600:
            return False
        key = prompt.lower()[:160]
        if key in seen_prompts:
            return False
        seen_prompts.add(key)
        if counts["s1"] < target_s1:
            stage1.append({"category": cat, "prompt": prompt, "response": response})
            counts["s1"] += 1
        elif counts["s2"] < target_s2:
            stage2_prompts.append({"category": cat, "prompt": prompt})
            counts["s2"] += 1
        return counts["s1"] >= target_s1 and counts["s2"] >= target_s2

    # 1. Magicoder-Evol-Instruct (5,500 S1 + 1,000 S2)
    c = {"s1": 0, "s2": 0}
    for row in stream_jsonl(
        "https://huggingface.co/datasets/ise-uiuc/Magicoder-Evol-Instruct-110K/resolve/main/data-evol_instruct-decontaminated.jsonl",
        max_lines=30000,
    ):
        if add_pair("magicoder", row.get("instruction", ""), row.get("response", ""), 5500, 1000, c):
            break
    print(f"[corpus] magicoder: s1={c['s1']} s2={c['s2']}", flush=True)

    # 2. CodeFeedback-Filtered-Instruction (4,500 S1 + 1,000 S2)
    c = {"s1": 0, "s2": 0}
    for row in stream_jsonl(
        "https://huggingface.co/datasets/m-a-p/CodeFeedback-Filtered-Instruction/resolve/main/CodeFeedback-Filtered-Instruction.jsonl",
        max_lines=30000,
    ):
        if add_pair("codefeedback", row.get("query", ""), row.get("answer", ""), 4500, 1000, c):
            break
    print(f"[corpus] codefeedback: s1={c['s1']} s2={c['s2']}", flush=True)

    # 3. Capybara multi-turn chat (4,000 S1 + 800 S2)
    c = {"s1": 0, "s2": 0}
    for row in stream_jsonl(
        "https://huggingface.co/datasets/LDJnr/Capybara/resolve/main/CapybaraPure_Decontaminated.jsonl",
        max_lines=25000,
    ):
        conv = row.get("conversation") or []
        if not isinstance(conv, list) or not conv:
            continue
        first_in = str(conv[0].get("input", "")).strip()
        first_out = str(conv[0].get("output", "")).strip()
        if len(first_in) < 25 or len(first_in) > 1400 or len(first_out) < 160:
            continue
        key = first_in.lower()[:160]
        if key in seen_prompts:
            continue
        seen_prompts.add(key)
        if c["s1"] < 4000:
            msgs = []
            tot_chars = 0
            for turn in conv[:3]:
                u = str(turn.get("input", "")).strip()
                a = str(turn.get("output", "")).strip()
                if not u or not a:
                    break
                if tot_chars + len(u) + len(a) > 3800 and msgs:
                    break
                msgs.append({"role": "user", "content": u})
                msgs.append({"role": "assistant", "content": a})
                tot_chars += len(u) + len(a)
            if msgs:
                stage1.append({"category": "capybara", "messages": msgs})
                c["s1"] += 1
        elif c["s2"] < 800:
            stage2_prompts.append({"category": "capybara", "prompt": first_in})
            c["s2"] += 1
        if c["s1"] >= 4000 and c["s2"] >= 800:
            break
    print(f"[corpus] capybara: s1={c['s1']} s2={c['s2']}", flush=True)

    # 4. OpenMathInstruct-1 correct solutions (2,000 S1 + 400 S2)
    c = {"s1": 0, "s2": 0}
    for row in stream_jsonl(
        "https://huggingface.co/datasets/nvidia/OpenMathInstruct-1/resolve/main/correct_solutions/train.jsonl",
        max_lines=30000,
    ):
        q = str(row.get("question", "")).strip()
        sol = clean_math_solution(str(row.get("generated_solution", "")))
        if add_pair("math", q, sol, 2000, 400, c):
            break
    print(f"[corpus] math: s1={c['s1']} s2={c['s2']}", flush=True)

    rng = random.Random(1234)
    rng.shuffle(stage1)
    rng.shuffle(stage2_prompts)

    s1_path = DATA_DIR / "stage1_broad.jsonl"
    s2_path = DATA_DIR / "stage2_prompts.jsonl"
    with s1_path.open("w", encoding="utf-8") as f:
        for r in stage1:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with s2_path.open("w", encoding="utf-8") as f:
        for r in stage2_prompts:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"[corpus] DONE: stage1={len(stage1)} ({s1_path.stat().st_size/1e6:.1f} MB) | "
        f"stage2_prompts={len(stage2_prompts)} ({s2_path.stat().st_size/1e6:.1f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
