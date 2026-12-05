"""Baseline (intentionally unfused / naive loop) kernels for tiny_lm.

Agents optimize this file (Tier-A fast reload) while Amber's CorpusNLLVerifier checks
prefill + cached S=1 decode NLL, prefill-vs-decode parity, and KV-state sensitivity.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # Unfused float32 variance + explicit elementwise scale
    x_f = x.float()
    var = (x_f * x_f).mean(dim=-1, keepdim=True)
    inv = torch.rsqrt(var + eps)
    return (x_f * inv * weight.float()).to(x.dtype)


def swiglu_mlp(x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor) -> torch.Tensor:
    # Deliberately unfused per-token loop baseline
    b, s, _ = x.shape
    rows = []
    for bi in range(b):
        seq_rows = []
        for si in range(s):
            h = x[bi, si]
            g = F.silu(h @ w_gate)
            u = h @ w_up
            seq_rows.append((g * u) @ w_down)
        rows.append(torch.stack(seq_rows, dim=0))
    return torch.stack(rows, dim=0)


def causal_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    start_pos: int,
    *,
    num_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """Naive Python-loop causal multi-head attention over cached KV [B, T, D]."""
    b, s, d = q.shape
    scale = 1.0 / math.sqrt(head_dim)
    qh = q.view(b, s, num_heads, head_dim)
    total_len = start_pos + s
    kh = k_cache[:, :total_len, :].view(b, total_len, num_heads, head_dim)
    vh = v_cache[:, :total_len, :].view(b, total_len, num_heads, head_dim)

    out = torch.empty((b, s, num_heads, head_dim), device=q.device, dtype=q.dtype)
    for bi in range(b):
        for si in range(s):
            valid = start_pos + si + 1
            for hi in range(num_heads):
                scores = (kh[bi, :valid, hi] @ qh[bi, si, hi]) * scale
                probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
                out[bi, si, hi] = probs @ vh[bi, :valid, hi]
    return out.reshape(b, s, d)


def lm_head_proj(h: torch.Tensor, lm_head: torch.Tensor) -> torch.Tensor:
    return h @ lm_head
