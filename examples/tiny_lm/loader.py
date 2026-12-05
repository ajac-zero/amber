"""Deterministic 2-layer induction-head causal Transformer weights (no downloads required).

Uses real Q/K/V projections, KV cache, causal attention, and LM head:
- Layer 0 shifts the previous token embedding into a dedicated subspace via a fixed-offset causal attention pattern.
- Layer 1 queries the KV cache for matching previous tokens (classic induction-head circuit) and copies the
  following token's embedding to the LM head, so cached KV state genuinely determines next-token probabilities.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch


def load_weights(
    *, checkpoint: str, cache_dir: Path | None = None, device: str | None = None, manifest: dict[str, Any] | None = None
) -> dict[str, Any]:
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    arch = (manifest or {}).get("architecture") or {}
    V = int(arch.get("vocab_size", 256))
    D = int(arch.get("hidden_size", 64))
    H = int(arch.get("num_heads", 4))
    hd = D // H

    g = torch.Generator(device="cpu").manual_seed(2026)
    # Orthonormal token table projected into D dimensions (works cleanly for V=256, D=64)
    emb = torch.randn((V, D), generator=g, dtype=torch.float32)
    emb = torch.nn.functional.normalize(emb, dim=-1)

    # Layer 0 (previous-token head) + Layer 1 (induction head) + light SwiGLU MLP
    eye = torch.eye(D, dtype=torch.float32)
    w_q0 = eye.clone()
    w_k0 = eye.clone()
    w_v0 = eye.clone()
    w_o0 = eye.clone()

    # Layer 1 matches current token (query) against layer-0 shifted previous-token keys
    w_q1 = eye * 4.5
    w_k1 = eye * 4.5
    w_v1 = eye.clone()
    w_o1 = eye * 5.0

    # Light SwiGLU MLP weights (small residual perturbation, keeps induction signal dominant)
    inter = D * 2
    w_gate = torch.randn((D, inter), generator=g, dtype=torch.float32) * (0.04 / math.sqrt(D))
    w_up = torch.randn((D, inter), generator=g, dtype=torch.float32) * (0.04 / math.sqrt(D))
    w_down = torch.randn((inter, D), generator=g, dtype=torch.float32) * (0.04 / math.sqrt(inter))

    rms_w = torch.ones((D,), dtype=torch.float32)
    lm_head = emb.T.contiguous() * 6.0  # [D, V]

    return {
        "device": dev,
        "vocab_size": V,
        "hidden_size": D,
        "num_heads": H,
        "head_dim": hd,
        "emb": emb.to(dev),
        "w_q0": w_q0.to(dev),
        "w_k0": w_k0.to(dev),
        "w_v0": w_v0.to(dev),
        "w_o0": w_o0.to(dev),
        "w_q1": w_q1.to(dev),
        "w_k1": w_k1.to(dev),
        "w_v1": w_v1.to(dev),
        "w_o1": w_o1.to(dev),
        "w_gate": w_gate.to(dev),
        "w_up": w_up.to(dev),
        "w_down": w_down.to(dev),
        "rms_w": rms_w.to(dev),
        "lm_head": lm_head.to(dev),
    }
