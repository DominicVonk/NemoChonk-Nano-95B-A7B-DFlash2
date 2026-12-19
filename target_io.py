"""Target safetensors embedding/head loader, batched online Splash extractor pipe, and Tekken v15 tokenizer."""

from __future__ import annotations

import glob
import json
import struct
import subprocess
from pathlib import Path
from typing import Optional

import mlx.core as mx
import numpy as np

REQ_MAGIC = 0x4E434558        # "NCEX" (single sequence)
RESP_MAGIC = 0x4E434853       # "NCHS"
BATCH_REQ_MAGIC = 0x4E434258  # "NCBX" (multi-lane batch)
BATCH_RESP_MAGIC = 0x4E434248 # "NCBH"


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = stream.readinto(mv[got:])
        if not r:
            raise EOFError(f"Expected {n} bytes from Splash extractor, got {got}")
        got += r
    return bytes(buf)


def load_single_bf16_tensor_from_dir(model_dir: str | Path, tensor_name: str) -> mx.array:
    """Read a single BF16 tensor directly by byte offset without loading other shard tensors."""
    shards = sorted(glob.glob(str(Path(model_dir) / "*.safetensors")))
    for shard in shards:
        with open(shard, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len))
            if tensor_name not in hdr:
                continue
            meta = hdr[tensor_name]
            assert meta["dtype"] == "BF16", f"Expected BF16 for {tensor_name}, got {meta['dtype']}"
            start, end = meta["data_offsets"]
            f.seek(8 + hdr_len + start)
            raw = f.read(end - start)
            arr_u16 = np.frombuffer(raw, dtype=np.uint16).reshape(meta["shape"])
            return mx.array(arr_u16).view(mx.bfloat16)
    raise KeyError(f"Tensor {tensor_name!r} not found in {model_dir}")


def load_frozen_target_io(model_dir: str | Path) -> tuple[mx.array, mx.array]:
    """Load frozen NemoChonk tok_embeddings.weight and output.weight in BF16 (~3.22 GiB total)."""
    tok_emb = load_single_bf16_tensor_from_dir(model_dir, "tok_embeddings.weight")
    lm_head = load_single_bf16_tensor_from_dir(model_dir, "output.weight")
    mx.eval(tok_emb, lm_head)
    return tok_emb, lm_head


class SplashExtractorClient:
    """Streams single or multi-lane batches to headless `nemochonk-extract` over stdin/stdout pipe."""

    def __init__(
        self,
        extractor_bin: str | Path,
        metallib_path: str | Path,
        model_dir: str | Path,
        weights: str = "auto",
        expert_memory_gb: int = 34,
        max_context: int = 2048,
        chunk_size: int = 4096,
        lanes: int = 8,
    ):
        self.lanes = lanes
        cmd = [
            str(extractor_bin),
            str(metallib_path),
            str(model_dir),
            "--weights",
            weights,
            "--expert-memory-gb",
            str(expert_memory_gb),
            "--max-context",
            str(max_context),
            "--chunk",
            str(chunk_size),
            "--lanes",
            str(lanes),
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            bufsize=0,
        )

    def extract_batch(self, seqs: list[np.ndarray]) -> list[mx.array]:
        """Send 1..lanes independent sequences and receive BF16 hidden_states [L_i, 5, 3072] each."""
        if not seqs:
            return []
        if len(seqs) > self.lanes:
            out: list[mx.array] = []
            for start in range(0, len(seqs), self.lanes):
                out.extend(self.extract_batch(seqs[start : start + self.lanes]))
            return out

        assert self.proc.stdin is not None and self.proc.stdout is not None
        arrs = [np.ascontiguousarray(s, dtype=np.uint32) for s in seqs]
        lens = [int(a.shape[0]) for a in arrs]
        count = len(arrs)

        self.proc.stdin.write(struct.pack("<II", BATCH_REQ_MAGIC, count))
        self.proc.stdin.write(struct.pack(f"<{count}I", *lens))
        for a in arrs:
            self.proc.stdin.write(a.tobytes())
        self.proc.stdin.flush()

        resp_hdr = _read_exact(self.proc.stdout, 16)
        magic, r_count, num_layers, hidden_dim = struct.unpack("<IIII", resp_hdr)
        if magic != BATCH_RESP_MAGIC or r_count != count:
            raise RuntimeError(f"Batch protocol mismatch: magic={hex(magic)} count={r_count} expected={count}")

        r_lens = struct.unpack(f"<{count}I", _read_exact(self.proc.stdout, count * 4))
        if list(r_lens) != lens:
            raise RuntimeError(f"Batch lengths mismatch: got {r_lens}, expected {lens}")

        results: list[mx.array] = []
        for seq_len in lens:
            nbytes = seq_len * num_layers * hidden_dim * 2
            hidden_bytes = _read_exact(self.proc.stdout, nbytes)
            arr_u16 = np.frombuffer(hidden_bytes, dtype=np.uint16).reshape(seq_len, num_layers, hidden_dim)
            results.append(mx.array(arr_u16).view(mx.bfloat16))
        return results

    def extract(self, input_ids: np.ndarray, loss_mask: Optional[np.ndarray] = None) -> mx.array:
        """Send one sequence and receive BF16 hidden_states [seq_len, 5, 3072]."""
        return self.extract_batch([input_ids])[0]

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                if self.proc.stdin is not None:
                    self.proc.stdin.write(struct.pack("<II", BATCH_REQ_MAGIC, 0))
                    self.proc.stdin.flush()
                    self.proc.stdin.close()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()

    def __enter__(self) -> "SplashExtractorClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class TekkenChatEncoder:
    """Encodes prompt + assistant response (or multi-turn chat) matching Splash server/tekken.py exactly."""

    def __init__(self, tekken_path: str | Path):
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

        self.mistral = MistralTokenizer.from_file(str(tekken_path))
        self.tekken = self.mistral.instruct_tokenizer.tokenizer
        self.eos_id = int(self.tekken.eos_id)
        self.think_open_id = int(self.tekken.get_special_token("[THINK]"))
        self.think_close_id = int(self.tekken.get_special_token("[/THINK]"))

    def encode_prompt_response(
        self,
        prompt: str,
        response: str,
        system: Optional[str] = None,
        reasoning: Optional[str] = None,
        reasoning_effort: str = "low",
        max_len: int = 1024,
    ) -> tuple[np.ndarray, np.ndarray]:
        from mistral_common.protocol.instruct.request import ChatCompletionRequest

        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        req = ChatCompletionRequest.from_openai(msgs, reasoning_effort=reasoning_effort)
        prompt_tokens = list(self.mistral.encode_chat_completion(req).tokens)

        if reasoning:
            # Thinking enabled: Splash appends [THINK] as prompt suffix, then model generates
            # reasoning + [/THINK] + response + EOS.
            prompt_tokens.append(self.think_open_id)
            r_toks = list(self.tekken.encode(reasoning, bos=False, eos=False))
            a_toks = list(self.tekken.encode(response, bos=False, eos=False))
            resp_tokens = r_toks + [self.think_close_id] + a_toks
        else:
            # Non-thinking: Splash server/tekken.py appends [THINK], [/THINK] (34, 35) to the prompt.
            prompt_tokens.extend([self.think_open_id, self.think_close_id])
            resp_tokens = list(self.tekken.encode(response, bos=False, eos=False))

        if not resp_tokens or resp_tokens[-1] != self.eos_id:
            resp_tokens.append(self.eos_id)

        full = prompt_tokens + resp_tokens
        mask = [0] * len(prompt_tokens) + [1] * len(resp_tokens)
        if len(full) > max_len:
            full = full[:max_len]
            mask = mask[:max_len]
        return np.asarray(full, dtype=np.int32), np.asarray(mask, dtype=np.uint8)

    def encode_messages(
        self,
        messages: list[dict],
        reasoning_effort: str = "low",
        max_len: int = 1024,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Encode multi-turn user/assistant conversation matching Splash Tekken v15 ([THINK][/THINK])."""
        from mistral_common.protocol.instruct.request import ChatCompletionRequest

        prefix_msgs: list[dict] = []
        full: list[int] = []
        mask: list[int] = []
        for m in messages:
            role = m.get("role", "")
            content = (m.get("content") or "").strip()
            if not content:
                continue
            if role == "system":
                if not prefix_msgs:
                    prefix_msgs.append({"role": "system", "content": content})
            elif role == "user":
                prefix_msgs.append({"role": "user", "content": content})
            elif role == "assistant":
                if not any(x["role"] == "user" for x in prefix_msgs):
                    continue
                req = ChatCompletionRequest.from_openai(prefix_msgs, reasoning_effort=reasoning_effort)
                prefix_tokens = list(self.mistral.encode_chat_completion(req).tokens)
                if not full:
                    full.extend(prefix_tokens)
                    mask.extend([0] * len(prefix_tokens))
                else:
                    prev_len = len(full)
                    if len(prefix_tokens) > prev_len:
                        delta = prefix_tokens[prev_len:]
                        full.extend(delta)
                        mask.extend([0] * len(delta))
                # Append non-thinking [THINK][/THINK] prompt suffix before assistant turn
                full.extend([self.think_open_id, self.think_close_id])
                mask.extend([0, 0])
                resp_tokens = list(self.tekken.encode(content, bos=False, eos=False))
                if not resp_tokens or resp_tokens[-1] != self.eos_id:
                    resp_tokens.append(self.eos_id)
                full.extend(resp_tokens)
                mask.extend([1] * len(resp_tokens))
                prefix_msgs.append({"role": "assistant", "content": content})
                if len(full) >= max_len:
                    break

        if len(full) > max_len:
            full = full[:max_len]
            mask = mask[:max_len]
        return np.asarray(full, dtype=np.int32), np.asarray(mask, dtype=np.uint8)
