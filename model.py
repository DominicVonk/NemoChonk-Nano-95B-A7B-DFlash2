"""MLX implementation of DFlash2DraftModel with 100% Splash & NeMo AutoModel parity."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten


@dataclass
class DFlash2Config:
    hidden_size: int = 3072
    vocab_size: int = 262144
    num_hidden_layers: int = 5
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 128
    intermediate_size: int = 6144
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    sliding_window: int = 2048
    max_position_embeddings: int = 1048576
    block_size: int = 8
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16
    mask_token_id: int = 500
    num_target_layers: int = 72
    target_layer_ids: list[int] = field(default_factory=lambda: [5, 21, 39, 57, 72])
    is_causal: bool = False
    capture_final_norm: bool = True
    target_hidden_reduction: str = "next_layer_mix"
    eos_token_id: int = 2
    pad_token_id: int = 11

    def to_splash_config_dict(self) -> dict:
        return {
            "architectures": ["DFlash2DraftModel"],
            "attention_bias": False,
            "attention_dropout": 0.0,
            "bos_token_id": 1,
            "dflash_config": {
                "block_size": self.block_size,
                "capture_final_norm": self.capture_final_norm,
                "conv_group_size": self.conv_group_size,
                "conv_kernel_size": self.conv_kernel_size,
                "mask_token_id": self.mask_token_id,
                "num_target_layers": self.num_target_layers,
                "selector_rank": self.selector_rank,
                "selector_top_k": self.selector_top_k,
                "target_hidden_reduction": self.target_hidden_reduction,
                "target_layer_ids": list(self.target_layer_ids),
            },
            "dtype": "bfloat16",
            "eos_token_id": self.eos_token_id,
            "head_dim": self.head_dim,
            "hidden_act": "silu",
            "hidden_size": self.hidden_size,
            "initializer_range": 0.02,
            "intermediate_size": self.intermediate_size,
            "is_causal": self.is_causal,
            "layer_types": ["sliding_attention"] * self.num_hidden_layers,
            "max_position_embeddings": self.max_position_embeddings,
            "max_window_layers": self.num_hidden_layers,
            "model_type": "qwen3",
            "num_attention_heads": self.num_attention_heads,
            "num_hidden_layers": self.num_hidden_layers,
            "num_key_value_heads": self.num_key_value_heads,
            "num_target_layers": self.num_target_layers,
            "pad_token_id": self.pad_token_id,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_parameters": {
                "rope_theta": self.rope_theta,
                "rope_type": "default",
            },
            "sliding_window": self.sliding_window,
            "tie_word_embeddings": False,
            "use_cache": True,
            "use_sliding_window": True,
            "vocab_size": self.vocab_size,
        }


def _rotate_half(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def compute_rope_cos_sin(position_ids: mx.array, head_dim: int, theta: float) -> tuple[mx.array, mx.array]:
    """Compute FP32 NeoX-style RoPE cos/sin tables: [B, L, head_dim]."""
    inv_freq = 1.0 / (theta ** (mx.arange(0, head_dim, 2, dtype=mx.float32) / float(head_dim)))
    freqs = position_ids.astype(mx.float32)[..., None] * inv_freq[None, None, :]  # [B, L, D/2]
    emb = mx.concatenate([freqs, freqs], axis=-1)  # [B, L, D]
    return mx.cos(emb), mx.sin(emb)


def apply_rope(
    q: mx.array,
    k: mx.array,
    cos: mx.array,
    sin: mx.array,
) -> tuple[mx.array, mx.array]:
    """Apply NeoX RoPE in FP32 and cast back to input dtype.

    q: [B, Hq, Q, D], k: [B, Hkv, ctx + Q, D], cos/sin: [B, ctx + Q, D] FP32.
    """
    dtype = q.dtype
    q_len = q.shape[2]
    cos_b = cos[:, None, :, :]
    sin_b = sin[:, None, :, :]
    cos_q = cos_b[:, :, -q_len:, :]
    sin_q = sin_b[:, :, -q_len:, :]

    q_f = q.astype(mx.float32)
    k_f = k.astype(mx.float32)
    q_out = (q_f * cos_q + _rotate_half(q_f) * sin_q).astype(dtype)
    k_out = (k_f * cos_b + _rotate_half(k_f) * sin_b).astype(dtype)
    return q_out, k_out


def build_dflash_attention_mask(
    anchor_positions: mx.array,
    block_keep_mask: mx.array,
    ctx_len: int,
    block_size: int,
    sliding_window: Optional[int] = 2048,
    causal: bool = False,
) -> mx.array:
    """Boolean mask [B, 1, N*block_size, ctx_len + N*block_size] matching NeMo dflash_mask.py & Splash.

    Each query in block b at offset o sees:
      1. context positions kv < anchor[b] (and (anchor[b] + o) - kv < sliding_window) if block_keep_mask[b]
      2. its own block's draft positions (bidirectional if not causal, else kv_offset <= o)
      3. nothing else
    """
    B, N = anchor_positions.shape
    Q = N * block_size
    KV = ctx_len + Q

    q_idx = mx.arange(Q, dtype=mx.int32).reshape(1, 1, Q, 1)
    kv_idx = mx.arange(KV, dtype=mx.int32).reshape(1, 1, 1, KV)

    q_block = q_idx // block_size
    q_in_block = q_idx - q_block * block_size
    anchor_exp = mx.repeat(anchor_positions.astype(mx.int32).reshape(B, 1, N, 1), block_size, axis=2)

    is_ctx = kv_idx < ctx_len
    ctx_visible = is_ctx & (kv_idx < anchor_exp)
    if sliding_window is not None:
        ctx_visible = ctx_visible & (((anchor_exp + q_in_block) - kv_idx) < sliding_window)

    is_noise = kv_idx >= ctx_len
    kv_block = (kv_idx - ctx_len) // block_size
    noise_visible = is_noise & (q_block == kv_block)
    if causal:
        kv_in_block = (kv_idx - ctx_len) - kv_block * block_size
        noise_visible = noise_visible & (kv_in_block <= q_in_block)

    keep = mx.repeat(block_keep_mask.astype(mx.bool_).reshape(B, 1, N, 1), block_size, axis=2)
    return (ctx_visible & keep) | noise_visible


def _grouped_dynamic_convolve(
    hidden: mx.array,
    dynamic: mx.array,
    base_kernel: mx.array,
    group_size: int,
    block_size: int,
) -> mx.array:
    """Two-tap depthwise in-block convolution matching draft.metal and draft_qwen3_dflash2.py.

    hidden: [B, N*block_size, H]
    dynamic: [B, N*block_size, 2, groups]
    base_kernel: [2, H]
    """
    B, seq_len, H = hidden.shape
    groups = H // group_size
    n_blocks = seq_len // block_size

    blocks = hidden.reshape(B, n_blocks, block_size, groups, group_size)
    dyn = dynamic.reshape(B, n_blocks, block_size, 2, groups, 1)

    # Tap 0: self position
    k0 = base_kernel[0].reshape(1, 1, 1, groups, group_size).astype(hidden.dtype) + dyn[:, :, :, 0]
    out = blocks * k0

    # Tap 1: predecessor within same block (0 at block position 0)
    prev = mx.concatenate(
        [mx.zeros((B, n_blocks, 1, groups, group_size), dtype=hidden.dtype), blocks[:, :, :-1]],
        axis=2,
    )
    k1 = base_kernel[1].reshape(1, 1, 1, groups, group_size).astype(hidden.dtype) + dyn[:, :, :, 1]
    out = out + prev * k1
    return out.reshape(B, seq_len, H)


class GroupedDynamicCausalConv(nn.Module):
    def __init__(self, hidden_size: int, kernel_size: int = 2, group_size: int = 16):
        super().__init__()
        assert hidden_size % group_size == 0
        assert kernel_size == 2
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.group_size = group_size
        groups = hidden_size // group_size
        # Identity init: tap 0 = 1.0, tap 1 = 0.0; dynamic correction = 0.0
        base = mx.zeros((2, kernel_size, hidden_size), dtype=mx.float32)
        base = mx.concatenate(
            [
                mx.ones((2, 1, hidden_size), dtype=mx.float32),
                mx.zeros((2, kernel_size - 1, hidden_size), dtype=mx.float32),
            ],
            axis=1,
        )
        self.base_kernel = base
        self.kernel_projection = nn.Linear(hidden_size, 2 * kernel_size * groups, bias=False)
        self.kernel_projection.weight = mx.zeros_like(self.kernel_projection.weight)

    def prepare(self, hidden: mx.array, block_size: int) -> tuple[mx.array, mx.array]:
        groups = self.hidden_size // self.group_size
        dyn = self.kernel_projection(hidden).reshape(*hidden.shape[:-1], 2, self.kernel_size, groups)
        convolved = _grouped_dynamic_convolve(
            hidden, dyn[..., 0, :, :], self.base_kernel[0], self.group_size, block_size
        )
        return convolved, dyn[..., 1, :, :]

    def finish(self, hidden: mx.array, dynamic: mx.array, block_size: int) -> mx.array:
        return _grouped_dynamic_convolve(
            hidden, dynamic, self.base_kernel[1], self.group_size, block_size
        )


class DFlash2Attention(nn.Module):
    def __init__(self, cfg: DFlash2Config):
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.scale = cfg.head_dim ** -0.5
        self.eps = cfg.rms_norm_eps

        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

    def __call__(
        self,
        hidden_states: mx.array,
        target_hidden: mx.array,
        cos: mx.array,
        sin: mx.array,
        attention_mask: Optional[mx.array],
    ) -> mx.array:
        B, Q, _ = hidden_states.shape
        S = target_hidden.shape[1]

        q = self.q_proj(hidden_states).reshape(B, Q, self.num_heads, self.head_dim)
        q = self.q_norm(q).transpose(0, 2, 1, 3)

        k_ctx = self.k_proj(target_hidden)
        k_noise = self.k_proj(hidden_states)
        v_ctx = self.v_proj(target_hidden)
        v_noise = self.v_proj(hidden_states)

        k = mx.concatenate([k_ctx, k_noise], axis=1).reshape(B, S + Q, self.num_kv_heads, self.head_dim)
        k = self.k_norm(k).transpose(0, 2, 1, 3)
        v = mx.concatenate([v_ctx, v_noise], axis=1).reshape(B, S + Q, self.num_kv_heads, self.head_dim)
        v = v.transpose(0, 2, 1, 3)

        q, k = apply_rope(q, k, cos, sin)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=attention_mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, Q, self.num_heads * self.head_dim)
        return self.o_proj(out)


class DFlash2MLP(nn.Module):
    def __init__(self, cfg: DFlash2Config):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class DFlash2DecoderLayer(nn.Module):
    def __init__(self, cfg: DFlash2Config):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.attention_conv = GroupedDynamicCausalConv(
            cfg.hidden_size, cfg.conv_kernel_size, cfg.conv_group_size
        )
        self.self_attn = DFlash2Attention(cfg)
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp_conv = GroupedDynamicCausalConv(
            cfg.hidden_size, cfg.conv_kernel_size, cfg.conv_group_size
        )
        self.mlp = DFlash2MLP(cfg)

    def __call__(
        self,
        hidden_states: mx.array,
        target_hidden: mx.array,
        cos: mx.array,
        sin: mx.array,
        attention_mask: Optional[mx.array],
        block_size: int,
    ) -> mx.array:
        residual = hidden_states
        h = self.input_layernorm(hidden_states)
        h, attn_dyn = self.attention_conv.prepare(h, block_size)
        h = self.self_attn(h, target_hidden, cos, sin, attention_mask)
        h = self.attention_conv.finish(h, attn_dyn, block_size)
        hidden_states = residual + h

        residual = hidden_states
        h = self.post_attention_layernorm(hidden_states)
        h, mlp_dyn = self.mlp_conv.prepare(h, block_size)
        h = self.mlp(h)
        h = self.mlp_conv.finish(h, mlp_dyn, block_size)
        return residual + h


class CandidateSelector(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, rank: int = 256, top_k: int = 16):
        super().__init__()
        self.vocab_size = vocab_size
        self.rank = rank
        self.top_k = top_k
        self.hidden_projection = nn.Linear(hidden_size, rank, bias=False)
        self.predecessor_codebook = mx.random.normal((vocab_size, rank)) * 0.02
        self.successor_codebook = mx.zeros((vocab_size, rank))

    def pair_scores(
        self,
        hidden: mx.array,
        unary: mx.array,
        candidate_ids: mx.array,
        predecessor_ids: mx.array,
    ) -> mx.array:
        """Score candidate_ids [..., K] given predecessor_ids [...] and draft hidden [..., H]."""
        h_proj = self.hidden_projection(hidden).astype(mx.float32)  # [..., R]
        pred_emb = self.predecessor_codebook[predecessor_ids].astype(mx.float32)  # [..., R]
        gate = pred_emb * h_proj  # [..., R]
        succ_emb = self.successor_codebook[candidate_ids].astype(mx.float32)  # [..., K, R]
        pairwise = mx.sum(gate[..., None, :] * succ_emb, axis=-1)  # [..., K]
        return unary.astype(mx.float32) + pairwise


class DFlash2DraftModel(nn.Module):
    def __init__(self, cfg: DFlash2Config):
        super().__init__()
        self.cfg = cfg
        self.fc = nn.Linear(len(cfg.target_layer_ids) * cfg.hidden_size, cfg.hidden_size, bias=False)
        self.hidden_norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.layers = [DFlash2DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)]
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.candidate_selector = CandidateSelector(
            vocab_size=cfg.vocab_size,
            hidden_size=cfg.hidden_size,
            rank=cfg.selector_rank,
            top_k=cfg.selector_top_k,
        )
        # Learnable mask token embedding exported to mask_embedding.safetensors
        # (Splash DFlashDraft::addMaskRows loads it for rows 1..7).
        self.mask_embedding = mx.random.normal((cfg.hidden_size,)) * 0.02
        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        for name, param in tree_flatten(self.trainable_parameters()):
            if "kernel_projection" in name or "base_kernel" in name or "candidate_selector" in name:
                continue
            if "mask_embedding" in name or "norm" in name:
                continue
            if param.ndim == 2:
                # Re-init linear weights with N(0, 0.02) matching Qwen3 / NeMo DFlash2
                pass
        # Apply N(0, 0.02) to all standard Linear layers cleanly
        for m in [self.fc, self.candidate_selector.hidden_projection]:
            m.weight = mx.random.normal(m.weight.shape) * std
        for layer in self.layers:
            for m in [
                layer.self_attn.q_proj,
                layer.self_attn.k_proj,
                layer.self_attn.v_proj,
                layer.self_attn.o_proj,
                layer.mlp.gate_proj,
                layer.mlp.up_proj,
                layer.mlp.down_proj,
            ]:
                m.weight = mx.random.normal(m.weight.shape) * std

    def project_context(self, target_hidden: mx.array) -> mx.array:
        return self.hidden_norm(self.fc(target_hidden))

    def __call__(
        self,
        noise_embedding: mx.array,
        target_hidden: mx.array,
        full_position_ids: mx.array,
        attention_mask: Optional[mx.array],
        block_size: Optional[int] = None,
    ) -> mx.array:
        bs = block_size if block_size is not None else self.cfg.block_size
        ctx = self.project_context(target_hidden)
        cos, sin = compute_rope_cos_sin(full_position_ids, self.cfg.head_dim, self.cfg.rope_theta)
        h = noise_embedding
        for layer in self.layers:
            h = layer(h, ctx, cos, sin, attention_mask, bs)
        return self.norm(h)

    def save_splash_checkpoint(self, output_dir: str | Path) -> None:
        """Export BF16 model.safetensors, mask_embedding.safetensors, and config.json for Splash."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        flat = dict(tree_flatten(self.parameters()))
        model_tensors: dict[str, mx.array] = {}
        mask_tensors: dict[str, mx.array] = {}
        for k, v in flat.items():
            v_bf16 = v.astype(mx.bfloat16)
            if k == "mask_embedding":
                mask_tensors["mask_embedding"] = v_bf16
            else:
                model_tensors[k] = v_bf16

        mx.eval(*model_tensors.values(), *mask_tensors.values())
        mx.save_safetensors(str(out / "model.safetensors"), model_tensors)
        mx.save_safetensors(str(out / "mask_embedding.safetensors"), mask_tensors)
        with open(out / "config.json", "w") as f:
            json.dump(self.cfg.to_splash_config_dict(), f, indent=2)
            f.write("\n")

    def load_splash_checkpoint(self, checkpoint_dir: str | Path) -> None:
        ckpt = Path(checkpoint_dir)
        weights = dict(mx.load(str(ckpt / "model.safetensors")))
        mask_path = ckpt / "mask_embedding.safetensors"
        if mask_path.exists():
            weights.update(dict(mx.load(str(mask_path))))
        self.update(tree_unflatten(list(weights.items())))
        mx.eval(self.parameters())
