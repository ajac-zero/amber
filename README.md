<p align="center">
  <img src="assets/amber-logo.png" alt="Amber logo" width="180" />
</p>

<h1 align="center">Amber</h1>

<p align="center">
  <strong>Model-agnostic GPU daemon (<code>amberd</code>) and continual compiler CLI (<code>amber</code>) for coding agents optimizing custom LLM inference engines (<code>amberlib</code>).</strong>
</p>

Amber contains **zero hardcoded model architectures or kernels**. Instead, coding agents deploy external 4-file model packages (`manifest.json`, `loader.py`, `model.py`, `kernels.py`) onto a persistent GPU daemon, iterate with fast two-tier hot-reload against a trusted full-vocabulary verifier, collaborate via a shared message board, promote verified wins atomically to live OpenAI-compatible serving (`:8000`), and emit standalone zero-dependency packages.

```text
  Coding Agent(s) (Claude Code / Codex / Amp / custom)
        │  amber info / profile / pull / eval / notes / promote / emit
        ▼
┌──────────────────────────────────────────────────────────────────────┐
│ amberd (single-GPU daemon)                                           │
│                                                                      │
│  Control Plane (:8765)                 Serving Plane (:8000)         │
│  ├─ Two-Tier Reload                    ├─ /v1/completions            │
│  │   • Tier-A fast (kernels/model)     ├─ /v1/chat/completions       │
│  │   • Tier-B structural (loader)      ├─ /v1/models                 │
│  ├─ Trusted CorpusNLLVerifier          └─ Live TelemetryCollector    │
│  │   • Full-vocab FP32 -log_softmax       (CTXxBATCH histogram +     │
│  │   • Prefill + cached S=1 decode         L1/TV traffic drift)      │
│  │   • Per-domain & per-doc tails                                    │
│  │   • Baseline-relative parity        Staging vs. Live Isolation:   │
│  │   • KV/SSM state sensitivity        staging evals never mutate    │
│  │   • Immutable S0 baseline           live :8000 until `promote`    │
│  └─ Multi-Agent Board + base_hash lock                               │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 60-Second Quickstart (CPU or CUDA, zero downloads)

Install Amber (zero external dependencies for core CLI/daemon; PyTorch required to run PyTorch model packages):

```bash
pip install -e ".[torch]"
```

Start the daemon with strict multi-agent base locking and redacted held-out verification:

```bash
amberd --host 127.0.0.1 --port 8765 --serve-port 8000 --require-base --redact-heldout
```

In a second terminal, deploy the included [`examples/tiny_lm`](examples/tiny_lm/) induction-head Transformer, watch `CorpusNLLVerifier` reject a vocab-tail bug and accept a clean vectorized speedup, then promote and emit:

```bash
export AMBER_URL=http://127.0.0.1:8765

amber deploy examples/tiny_lm
amber pull /tmp/work_tiny

# Fast-but-buggy candidate (corrupts one tail logit) -> REJECTED_NUMERICS
cp examples/tiny_lm/candidates/buggy_tail/kernels.py /tmp/work_tiny/kernels.py
amber eval --files /tmp/work_tiny/kernels.py --name buggy_tail --summary

# Clean vectorized candidate -> ACCEPTED (~45% faster, 0.0000 delta-NLL)
cp examples/tiny_lm/candidates/fast_fused/kernels.py /tmp/work_tiny/kernels.py
amber eval --files /tmp/work_tiny/kernels.py --name fast_fused --summary

amber board --summary
amber promote
amber emit /tmp/emitted_tiny_lm
```

Point any coding agent at `AMBER_URL` with [`AGENT_SKILL.md`](AGENT_SKILL.md) to run autonomous optimization loops.

---

## H100 Case Study: `Qwen/Qwen4-35B-A3B-FP8`

We tested Amber v2 end-to-end on a single **NVIDIA H100 NVL (94 GB)** with an external 4-file printed engine for `Qwen/Qwen4-35B-A3B-FP8` (40 layers combining HyperConnections, Gated DeltaNet, full GQA, 256-expert block-128 FP8 MoE, and per-layer embeddings).

| Stage | How it was produced | `256×1` (B=1) | `1024×4` (B=4) | `uniform` | Speedup vs. S0 | Verifier |
|---|---|---:|---:|---:|---:|---|
| **S0** | Reference PyTorch package (verified exact L0–L3 vs. HF) | `137.20 ms` | `373.40 ms` | `255.30 ms` | `1.0×` | Frozen baseline |
| **S1** | Agent fused Triton block-128 FP8 MoE | `58.21 ms` | `79.98 ms` | `69.10 ms` | `3.7×` | Legacy top-5 KL |
| **S2** | Contiguous `BatchState` + UVA PLE + full 40-layer CUDA Graph | `16.70 ms` | `23.09 ms` | `19.89 ms` | `12.8×` | Legacy top-5 KL |
| **S3** | 2 agents in parallel (`amber notes`/`pull` + Tier-B structural reload) | `12.39 ms` (`0.048%` CV) | `17.93 ms` (`0.079%` CV) | `15.16 ms` | `16.8×` | Verified zero drift on `CorpusNLLVerifier` (`−0.0020` val ΔNLL) |
| **Blind `v5`** | **1 blind agent (`thinkingLevel: high`, zero hints, 5 evals)** | **`7.17 ms`** (`0.036%` CV, **139.4 tok/s**) | **`10.20 ms`** (`0.092%` CV, **392.0 tok/s**) | **`8.69 ms`** | **`29.4×`** (`19.1×` B=1, `36.6×` B=4) | **`CorpusNLLVerifier` bit-exact (`0.0000` ΔNLL)** |

### Notes on the H100 result
* **Where we stopped:** The blind high-thinking run reached `7.17 ms` B=1 / `10.20 ms` B=4 at eval #5 (cutting launches from `~3,800 → ~1,285` per step while leaving cuBLAS linears `~40%` of remaining time and MoE expert GEMMs untouched). Compute access cut out during eval #6 (`v6`, which tested ~5–10% faster locally), so `v5` was accepted and committed on the daemon but live `:8000` serving and `final_holdout` replay on `v5` remain pending until GPU access is restored.
* **Vendor reference:** For context, vendor `vllm:qwen4` on the same H100 NVL runs at `~5.7 ms/step` without speculative decoding (`~2.5 ms/tok` effective with MTP-3).
* **What the blind agent discovered on its own:** In evals #1–#4, non-exact FP32 summation-order changes in a 256-expert MoE + HyperConnections model flipped discrete top-8 router boundaries enough to push single-document NLL tails past `0.05` (`+0.0507`). Rather than weakening the gate, the agent reverse-engineered ATen's and cuBLAS's exact reduction trees (including `gatherTopK` + a 32-slot bitonic sort matching tie-break order) inside fused Triton kernels, achieving `−42.7%` over S3 with `0.0000` ΔNLL.

---

## Why `CorpusNLLVerifier` Exists (4-Arm H100 Audit)

Standard inference-compiler verifiers fail in subtle ways:
1. **Top-K support KL** re-normalizes over top-K reference tokens only, so it is blind to probability mass leaking into the vocabulary tail.
2. **Mean corpus NLL alone** can miss real decode-path bugs: in our 4-arm H100 audit on a pinned 54-doc 3-domain Qwen4 corpus, injecting a deliberate `pos - 1` RoPE bug in decode moved mean decode ΔNLL by only **`+0.0007` nats**, yet blew up single-doc ΔNLL (`+0.0823`) and prefill-vs-decode parity (`0.0484` agg / `0.2218` doc vs. `0.0217 / 0.0697` baseline).

`CorpusNLLVerifier` is owned by Amber (never delegated to agent-editable `model.py`), clones logits to defeat static-buffer aliasing, computes exact vocab-chunked FP32 `-log_softmax` with a full NaN/Inf scan, pins an immutable S0 baseline across `promote`/`restart`/`rollback`, and gates on:
* Aggregate, per-domain, and worst single-document ΔNLL across **both prefill and cached `S=1` decode**
* **Baseline-relative prefill-vs-decode parity** (`candidate <= baseline_floor + margin`)
* **State sensitivity** (wrong-prefix and zero-state probes verifying cached KV/SSM state is actually used)
* **Redacted held-out split** (`--redact-heldout`) so agents cannot adaptively overfit to held-out documents

---

## CLI Overview

```bash
amber info                                          # GPU, runtime versions, active deployment, drift
amber status                                        # baseline/incumbent latency, target weights, committed stack
amber telemetry                                     # live serving CTXxBATCH histogram + L1/TV drift score
amber target --from-telemetry                       # lock target weights to live serving traffic
amber target --shapes 4096x16:0.8,512x16:0.2        # or lock target to an explicit batch workload
amber profile --key 1024x4 --top 15                 # CUDA kernel profile of active incumbent
amber pull ./work                                   # download winning files + .amber_base (source_hash)
amber eval --files ./work/kernels.py --name my_opt  # evaluate (JSON on stdout, compact summary on stderr)
amber eval --files ./work/kernels.py --name x --summary  # compact verdict summary only
amber board --summary                               # compact history with timings, NLL, parity, failure reasons
amber notes / amber post --kind claim "..."         # multi-agent coordination board
amber promote / amber rollback / amber restart      # live serving lifecycle
amber verify-bench --cmd "python bench.py"          # outer benchmark against AMBER_SERVE_URL
amber emit ./dist/my_engine                         # export standalone 4-file package
```

---

## Scope & Current Limitations

Amber v2 is intentionally narrow and honest about what it does and does not do today:

* **Single-GPU focus:** No multi-GPU tensor/pipeline parallelism orchestration yet.
* **Serving concurrency:** `:8000` serves requests through the deployed package's `generate()` (single-request unless your package wraps a continuous-batching engine).
* **Single-step timing:** Timing measures `ms/step` per `(ctx, batch)` shape, not effective `ms/committed_token` for speculative decoding (MTP/EAGLE).
* **Python package slots:** Editable tracked files are `loader.py`, `model.py`, `kernels.py` (agents can still compile inline CUDA via `torch.utils.cpp_extension.load_inline`, but standalone `.cu` files are not tracked as separate slots yet).

---

## Running Tests

```bash
# Core stdlib tests (no PyTorch required)
python3 -m unittest tests/test_amber_v2.py -v

# Real PyTorch CorpusNLLVerifier + daemon + examples/tiny_lm tests
pytest tests/test_corpus_nll_amber.py -v
```

## License

MIT — see [`LICENSE`](LICENSE).
