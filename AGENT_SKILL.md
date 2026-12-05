# Amber v2 — Agent Skill & Contract

You are connected to an **Amber v2** GPU daemon (`amberd`) via `AMBER_URL` (default `http://127.0.0.1:8765`).
Amber is completely model-agnostic: it knows no model architectures or kernels. You print, deploy, monitor, and
continually optimize any LLM engine on the user's GPU.

## 1. Inspect the GPU & Live State

```bash
amber info        # GPU model, VRAM, PyTorch/Triton/Resin versions, active deployment, drift summary
amber status      # baseline/incumbent latency, active target weights, committed stack, tolerance budget
amber telemetry   # live serving histogram (CTXxBATCH), TTFT/TPOT p50/p95, drift_score, needs_optimization
```

## 2. Print & Deploy Any Model (`amber deploy`)

Create a 4-file folder for the target `(checkpoint, GPU)` and deploy it with `amber deploy <dir>`:

```text
my_model/
├── manifest.json   # name, checkpoint, keys ([[ctx, batch], ...]), regimes, verifier limits, optional prompts_path/reference_logits_path
├── loader.py       # load_weights(checkpoint, cache_dir, device, manifest) -> Weights
├── model.py        # build_runner(weights, kernels, manifest) -> Runner  (+ optional rebind_runner)
└── kernels.py      # Triton / CUDA / PTX / vendor kernels
```

The `Runner` returned by `build_runner` must provide either:
- **Resin Core runner** (integrating `resin.Engine` + CUDA-graph runner exposing `_run_cuda_graph`), **or**
- **Direct `PrintedRunner`** exposing:
  - `teacher_forced(prompts: list[list[int]], steps: int, ref: list | None) -> [argmax (S,B), vals (S,B,K), ids (S,B,K)]`
  - `make_timed(prompts: list[list[int]], decode_steps: int) -> fn` (with `fn.reset(steps)` method)
  - `generate(prompt_ids: list[int], max_tokens: int, temperature: float)` — **important:** if you optimize decode with CUDA graphs or custom state, implement `generate()` using that exact same fast path so live `:8000` serving gets the full speedup (and `amber verify-bench` confirms it!).

## 3. Target Live Drift or an Explicit Batch Job (`amber target`)

- **Hourly drift check:** Run `amber telemetry`. If `needs_optimization` is `true` (e.g., `drift_score >= 0.20`), lock onto live traffic:
  ```bash
  amber target --from-telemetry
  ```
- **Explicit upcoming batch job:** Lock directly onto the user's batch shapes:
  ```bash
  amber target --shapes 4096x16:0.8,512x16:0.2 --name nightly_batch
  ```

## 4. Collaborate Across Multiple Agents (`amber notes`, `amber post`, `amber pull`)

Multiple coding agents can connect to the same `amberd` simultaneously without clobbering each other:

```bash
amber notes                                          # read peer claims, findings, dead ends, and handoffs
amber post --agent kestrel_1 --kind claim "Taking Tier-B loader.py projection fusion; leaving GDN Triton decode free"
amber pull ./work                                    # downloads latest winning files + writes .amber_base (source_hash)
```

When you run `amber eval --files ./work/kernels.py ...`, Amber automatically sends `.amber_base` (`--base <source_hash>`). If a peer committed a win while you were editing, Amber returns `rejected_stale_base` instead of overwriting their work—just run `amber pull`, merge your change on top of their win, and re-submit!

## 5. Optimize with Two-Tier Reload (`amber profile` + `amber eval`)

1. Profile the current incumbent:
   ```bash
   amber profile --key 1024x4 --top 15
   ```
2. Edit `kernels.py` / `model.py` (**Tier-A fast reload**: keeps VRAM weights loaded, hot-reloads modules + recaptures graphs) or `loader.py` (**Tier-B structural reload**: runs weight repacking/layout transforms with content-addressed disk caching).
3. Submit candidates:
   ```bash
   amber eval --files cand/kernels.py cand/model.py --name fused_hc --hypothesis "fuse HC combine + RMSNorm"
   amber eval --files cand/loader.py cand/kernels.py --name repack_fp8 --hypothesis "repack expert weights for Hopper WGMMA"
   amber eval --files cand/kernels.py --name fast_try --summary   # compact verdict only (omits full JSON)
   amber board --summary                                          # compact table with scores, NLL, parity, and failure reasons
   ```
   Every `amber eval` prints full JSON to `stdout` AND a 3–5 line compact summary (verdict, timings, gains, corpus-NLL deltas, baseline-relative parity limits, and failure reasons) to `stderr`, so piping `2>&1 | tail -n 15` always preserves the verdict.
   Default verification is `tolerant` (`CorpusNLLVerifier` when configured in `manifest.json`: full-vocab prefill + cached S=1 decode ΔNLL, domain/doc tail limits, state sensitivity, and baseline-relative prefill-vs-decode parity `cand <= base + margin`; or legacy `DistributionVerifier`). Every eval reports exact tolerance budget usage and `reload_tier`.

## 6. Promote, Verify & Rollback

```bash
amber promote                              # atomically promotes winning stack to live :8000 serving & resets drift
amber verify-bench --cmd "python eval.py"  # optional outer benchmark check against live AMBER_SERVE_URL
amber rollback                             # instant rollback to prior promoted revision
amber restart                              # cleanly reset GPU runtime & replay committed stack
amber emit ./dist/specialized_engine       # export standalone package with zero Amber dependency
```
