---
name: amber
description: Deploy, profile, optimize, and verify custom GPU LLM inference engines against a live Amber daemon (amberd) using the amber CLI. Use when building or hardening a model package, responding to live serving traffic drift, running two-tier kernel or weight-layout optimizations, or collaborating across multiple optimization agents.
---

# Amber — Agent Skill & Contract

You are connected to an **Amber** GPU daemon (`amberd`) via `AMBER_URL` (default `http://127.0.0.1:8765`).
Amber is completely model-agnostic: it contains no model architectures or kernels. You print, deploy, monitor, and
continually optimize custom LLM inference engines on the user's GPU.

Install the lightweight zero-dependency client CLI if it is not already on `PATH` (use `--timeout <sec>` or `AMBER_TIMEOUT` for long-running evals/deploys; default `1800s`):

```bash
pip install amberlib
```

## 1. Inspect the GPU & Live State

```bash
amber info        # GPU model, VRAM, PyTorch/Triton versions, active deployment, prefix_cache, drift summary
amber status      # baseline_prepared, baseline/incumbent latency, active target weights, committed stack
amber telemetry   # live serving histogram (CTXxBATCH), TTFT/TPOT p50/p95, drift_score, needs_optimization
amber prepare     # if booted in serve-first mode (`amber run` / `amberd --serve-first`), run S0 baseline prep
```

## 2. Print & Deploy Any Model (`amber run`, `amber init`, `amber deploy`)

You can scaffold an editable 4-file starter from any HuggingFace model with `amber init <model> -o <dir> --build-corpus` (or use `amberlib.quant` helpers `pack_w4a16`, `w4a16_linear`, `quantize_module_linears`, `load_or_pack_cache`, `read_gguf_info` in `loader.py` for 12–24 GB GPUs), or create a 4-file folder directly and deploy it with `amber deploy <dir>`:

```text
my_model/
├── manifest.json   # name, checkpoint, keys ([[ctx, batch], ...]), regimes, verifier & corpus_splits
├── loader.py       # load_weights(checkpoint, cache_dir, device, manifest) -> Weights
├── model.py        # build_runner(weights, kernels, manifest) -> Runner  (+ optional rebind_runner)
└── kernels.py      # Triton / CUDA / PTX / vendor kernels
```

The `Runner` returned by `build_runner` must expose:
- `forward(ids: Tensor, state, logits_for: str = "last" | "all") -> Tensor` (used by Amber's framework-owned `CorpusNLLVerifier` across prefill + cached `S=1` decode)
- `_acquire_decode_state(b: int)` (or `new_batch_state` / `new_state`)
- `make_timed(prompts: list[list[int]], decode_steps: int) -> fn` (with `fn.reset(steps)` method)
- `generate(prompt_ids: list[int], max_tokens: int, temperature: float)` — **important:** implement `generate()` using the same fast path (CUDA graphs / fused decode kernels) so live `:8000` serving gets the full speedup.
- `teacher_forced(prompts, steps, ref)` (used for strict/incremental repeat checks or legacy `DistributionVerifier`)

## 3. Target Live Drift or an Explicit Batch Job (`amber target`)

- **Traffic drift check:** Run `amber telemetry`. If `needs_optimization` is `true`, lock onto live traffic:
  ```bash
  amber target --from-telemetry
  ```
- **Explicit upcoming batch job:** Lock directly onto target `(ctx, batch)` shapes:
  ```bash
  amber target --shapes 4096x16:0.8,512x16:0.2 --name nightly_batch
  ```

## 4. Collaborate Across Multiple Agents (`amber notes`, `amber post`, `amber pull`)

Multiple coding agents can connect to the same `amberd` simultaneously without clobbering each other:

```bash
amber notes                                          # read peer claims, findings, dead ends, and handoffs
amber post --agent agent_1 --kind claim "Taking Tier-B loader.py projection fusion; leaving attention decode free"
amber pull ./work                                    # downloads latest winning files + writes .amber_base (source_hash)
```

When you run `amber eval --files ./work/kernels.py ...`, Amber automatically sends `.amber_base` (`--base <source_hash>`). If a peer committed a win while you were editing, Amber returns `rejected_stale_base` instead of overwriting their work—run `amber pull`, rebase your change onto their win, and re-submit.

## 5. Optimize with Two-Tier Reload (`amber profile` + `amber eval`)

1. Profile the current incumbent:
   ```bash
   amber profile --key 1024x4 --top 15
   ```
2. Edit `kernels.py` / `model.py` (**Tier-A fast reload**: keeps VRAM weights loaded, hot-reloads modules + recaptures graphs) or `loader.py` (**Tier-B structural reload**: runs weight repacking/layout transforms with content-addressed disk caching).
3. Submit candidates:
   ```bash
   amber eval --files ./work/kernels.py ./work/model.py --name fused_norm --hypothesis "fuse residual + RMSNorm"
   amber eval --files ./work/loader.py ./work/kernels.py --name repack_fp8 --hypothesis "repack weights for WGMMA"
   amber eval --files ./work/kernels.py --name fast_try --summary   # compact verdict only (omits full JSON)
   amber board --summary                                            # compact table with timings, NLL, parity, failures
   ```
   Every `amber eval` prints full JSON to `stdout` and a 3–5 line compact summary (verdict, timings, gains, corpus-NLL deltas, baseline-relative parity limits, and failure reasons) to `stderr`, so piping `2>&1 | tail -n 15` always preserves the verdict.

   Under `CorpusNLLVerifier`, candidates are gated against an immutable frozen S0 baseline on:
   - Full-vocabulary FP32 `-log_softmax` ΔNLL across **prefill + cached `S=1` decode** (aggregate, per-domain, and worst single document)
   - **Baseline-relative prefill-vs-decode parity** (`candidate <= baseline_floor + margin`)
   - **State sensitivity** (wrong-prefix and zero-state probes)
   - **Redacted held-out split** (enabled by default in `amberd`)

## 6. Promote, Verify & Emit

```bash
amber promote                              # atomically promotes winning stack to live :8000 serving & resets drift
amber verify-bench --cmd "python eval.py"  # optional outer benchmark check against live AMBER_SERVE_URL
amber rollback                             # instant rollback to prior promoted revision
amber restart                              # cleanly reset GPU runtime & replay committed stack
amber emit ./dist/specialized_engine       # export standalone 4-file package with zero Amber dependency
```
