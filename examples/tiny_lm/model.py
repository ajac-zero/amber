"""Minimal PrintedRunner implementing Amber's forward / make_timed / generate contract."""

from __future__ import annotations

from typing import Any

import torch


class TinyKVState:
    def __init__(self, batch_size: int, max_seq: int, hidden_size: int, device: torch.device):
        self.pos = 0
        self.k = torch.zeros((batch_size, max_seq, hidden_size), device=device, dtype=torch.float32)
        self.v = torch.zeros((batch_size, max_seq, hidden_size), device=device, dtype=torch.float32)
        self.prev_emb = torch.zeros((batch_size, hidden_size), device=device, dtype=torch.float32)


class TinyLMRunner:
    def __init__(self, weights: dict[str, Any], kernels: Any, manifest: dict[str, Any]):
        self.w = weights
        self.kernels = kernels
        self.manifest = manifest
        self.device: torch.device = weights["device"]
        self.V: int = weights["vocab_size"]
        self.D: int = weights["hidden_size"]
        self.H: int = weights["num_heads"]
        self.hd: int = weights["head_dim"]
        self.max_seq: int = int((manifest.get("architecture") or {}).get("max_seq_len", 512))

    def _acquire_decode_state(self, b: int = 1) -> TinyKVState:
        return TinyKVState(b, self.max_seq, self.D, self.device)

    @torch.inference_mode()
    def forward(self, ids: torch.Tensor, state: TinyKVState, logits_for: str = "last") -> torch.Tensor:
        """Exact stateful forward supporting both prefill (S>1, logits_for='all') and cached decode (S=1)."""
        ids = ids.to(self.device, dtype=torch.long)
        b, s = ids.shape
        start = state.pos
        w = self.w
        k = self.kernels

        x = w["emb"][ids]  # [B, S, D]

        # Layer 0: shift previous token into key slot for each position (induction key = prev_tok, value = curr_tok)
        prev = torch.empty_like(x)
        prev[:, 0, :] = state.prev_emb[:b]
        if s > 1:
            prev[:, 1:, :] = x[:, :-1, :]
        state.prev_emb[:b].copy_(x[:, -1, :])

        k1 = prev @ w["w_k1"]
        v1 = x @ w["w_v1"]
        state.k[:b, start : start + s, :].copy_(k1)
        state.v[:b, start : start + s, :].copy_(v1)

        # Layer 1: causal induction attention over cached KV + light SwiGLU residual
        q1 = x @ w["w_q1"]
        attn = k.causal_attention(q1, state.k[:b], state.v[:b], start, num_heads=self.H, head_dim=self.hd)
        h = attn @ w["w_o1"]
        h = h + k.swiglu_mlp(k.rms_norm(h, w["rms_w"]), w["w_gate"], w["w_up"], w["w_down"])
        state.pos = start + s

        if logits_for == "all":
            return k.lm_head_proj(h, w["lm_head"])
        return k.lm_head_proj(h[:, -1, :], w["lm_head"])

    @torch.inference_mode()
    def teacher_forced(self, prompts: list[list[int]], steps: int, ref: list | None) -> list[torch.Tensor]:
        """Minimal reference hook used for strict/incremental repeat checks."""
        b = len(prompts)
        state = self._acquire_decode_state(b=b)
        max_len = min(len(p) for p in prompts)
        ids = torch.tensor([p[:max_len] for p in prompts], device=self.device, dtype=torch.long)
        logits = self.forward(ids, state, logits_for="last")
        argmax_l, vals_l, ids_l = [], [], []
        for step in range(steps):
            v, idx = torch.topk(logits, k=5, dim=-1)
            tok = idx[:, 0]
            argmax_l.append(tok)
            vals_l.append(v)
            ids_l.append(idx)
            if step + 1 < steps:
                nxt = ref[0][step].to(self.device) if ref is not None else tok
                logits = self.forward(nxt.view(b, 1), state, logits_for="last")
        return [torch.stack(argmax_l, 0), torch.stack(vals_l, 0), torch.stack(ids_l, 0)]

    def make_timed(self, prompts: list[list[int]], decode_steps: int):
        b = len(prompts)
        ctx = min(len(p) for p in prompts)
        ids = torch.tensor([p[:ctx] for p in prompts], device=self.device, dtype=torch.long)
        state = self._acquire_decode_state(b=b)
        with torch.inference_mode():
            logits = self.forward(ids, state, logits_for="last")
            next_tok = logits.argmax(dim=-1, keepdim=True)
        saved_k = state.k[:, :ctx, :].clone()
        saved_v = state.v[:, :ctx, :].clone()
        saved_prev = state.prev_emb.clone()

        def reset(_n: int = 0) -> None:
            state.pos = ctx
            state.k[:, :ctx, :].copy_(saved_k)
            state.v[:, :ctx, :].copy_(saved_v)
            state.prev_emb.copy_(saved_prev)

        def step() -> None:
            nonlocal next_tok
            if state.pos >= self.max_seq - 1:
                reset()
            with torch.inference_mode():
                out = self.forward(next_tok, state, logits_for="last")
                next_tok = out.argmax(dim=-1, keepdim=True)

        step_obj: Any = step
        step_obj.reset = reset
        return step_obj

    @torch.inference_mode()
    def generate(self, prompt_ids: list[int], max_tokens: int = 32, temperature: float = 0.0) -> list[int]:
        state = self._acquire_decode_state(b=1)
        ids = torch.tensor([prompt_ids], device=self.device, dtype=torch.long)
        logits = self.forward(ids, state, logits_for="last")
        out: list[int] = []
        for _ in range(max_tokens):
            tok = int(logits.argmax(dim=-1).item())
            out.append(tok)
            if state.pos >= self.max_seq - 1:
                break
            logits = self.forward(torch.tensor([[tok]], device=self.device, dtype=torch.long), state, logits_for="last")
        return out


def build_runner(*, weights: dict[str, Any], kernels: Any, manifest: dict[str, Any]) -> TinyLMRunner:
    return TinyLMRunner(weights, kernels, manifest)
