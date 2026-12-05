# `tiny_lm` — 60-Second Runnable Amber Example

A self-contained 2-layer causal induction-head Transformer in plain PyTorch (no downloads, runs on CPU or CUDA).

* **Baseline (`kernels.py`)**: intentionally naive Python-loop causal attention and per-token SwiGLU MLP.
* **`candidates/buggy_tail/kernels.py`**: fast vectorized ops with a single-logit vocab-tail corruption (`logits[..., -1] = 8.0`) — caught and rejected by Amber's full-vocab `CorpusNLLVerifier`.
* **`candidates/fast_fused/kernels.py`**: clean vectorized attention + SwiGLU — accepted with `0.0000` ΔNLL and ~45% lower step latency.

## Run it

Terminal 1 (daemon):
```bash
amberd --host 127.0.0.1 --port 8765 --serve-port 8000 --require-base --redact-heldout
```

Terminal 2 (agent / developer CLI):
```bash
export AMBER_URL=http://127.0.0.1:8765

amber deploy examples/tiny_lm
amber pull /tmp/work_tiny

# 1) Submit a fast-but-buggy candidate -> rejected by CorpusNLLVerifier
cp examples/tiny_lm/candidates/buggy_tail/kernels.py /tmp/work_tiny/kernels.py
amber eval --files /tmp/work_tiny/kernels.py --name buggy_tail --summary

# 2) Submit a clean vectorized candidate -> accepted & committed
cp examples/tiny_lm/candidates/fast_fused/kernels.py /tmp/work_tiny/kernels.py
amber eval --files /tmp/work_tiny/kernels.py --name fast_fused --summary

# 3) Inspect board, promote to live :8000 serving, and emit standalone package
amber board --summary
amber promote
amber emit /tmp/emitted_tiny_lm
```
