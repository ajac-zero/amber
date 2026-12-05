"""Deliberately buggy candidate: fast vectorized ops + subtle vocab-tail corruption.

Demonstrates why Amber's full-vocab CorpusNLLVerifier catches silent logit-tail bugs
that conditional top-5 KL verifiers can miss.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x_f = x.float()
    return (x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()).to(x.dtype)


def swiglu_mlp(x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor) -> torch.Tensor:
    return (F.silu(x @ w_gate) * (x @ w_up)) @ w_down


def causal_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    start_pos: int,
    *,
    num_heads: int,
    head_dim: int,
) -> torch.Tensor:
    b, s, d = q.shape
    total_len = start_pos + s
    qh = q.view(b, s, num_heads, head_dim).transpose(1, 2)
    kh = k_cache[:, :total_len, :].view(b, total_len, num_heads, head_dim).transpose(1, 2)
    vh = v_cache[:, :total_len, :].view(b, total_len, num_heads, head_dim).transpose(1, 2)
    scores = torch.matmul(qh, kh.transpose(-2, -1)) * (1.0 / math.sqrt(head_dim))
    if s > 1:
        q_pos = torch.arange(start_pos, total_len, device=q.device)[:, None]
        k_pos = torch.arange(0, total_len, device=q.device)[None, :]
        scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
    probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    return torch.matmul(probs, vh).transpose(1, 2).contiguous().view(b, s, d)


def lm_head_proj(h: torch.Tensor, lm_head: torch.Tensor) -> torch.Tensor:
    logits = h @ lm_head
    # Corrupt one tail vocab slot -> shifts log-partition Z and blows up full-vocab NLL!
    logits = logits.clone()
    logits[..., -1] = 8.0
    return logits
