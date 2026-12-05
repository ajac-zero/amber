<p align="center">
  <img src="https://raw.githubusercontent.com/ajac-zero/amber/main/assets/amber-logo.png" alt="Amber logo" width="160" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11%2B-3776AB?style=flat-square" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/license-MIT-F59E0B?style=flat-square" alt="MIT License" />
</p>

# Amber
On-demand, continuously hardening custom LLM inference engines.

## What this project is about

Amber is a framework for agents to build custom inference engines that perfectly fit *YOUR* hardware and *YOUR* workload.

When inference was tied to dozens of engineering hours, the most optimal path was for the community to all work on a shared inference engine that would serve everyone. Although this is a heroic effort, it results in an accumulation of edge cases as user environments grows. The idea behind Amber, inspired by [Resin] and [Together Compiler], is that agents can now build *AND* continuously adapt an inference engine based on your hardware and your workload charateristic, using any agent you wish.

## How this project works

Amber contains **zero hardcoded model architectures or kernels**. Instead, coding agents deploy 'model packages' onto a persistent GPU daemon, iterate with fast two-tier hot-reload against a trusted full-vocabulary verifier, collaborate via a shared message board, promote verified wins atomically to a live OpenAI-compatible server, and emit standalone zero-dependency packages.

```mermaid
flowchart TB
    Agents["Coding Agent(s)<br/>(Claude Code / Codex / Amp / custom)"]
    Clients["Inference Clients<br/>(OpenAI SDK / curl)"]

    subgraph Daemon["amberd — Single-GPU Daemon"]
        direction LR

        subgraph Control["Control Plane (:8765)"]
            direction TB
            Reload["Two-Tier Reload<br/>• Tier-A fast (kernels.py / model.py)<br/>• Tier-B structural (loader.py)"]
            Verifier["Trusted CorpusNLLVerifier<br/>• Full-vocab FP32 -log_softmax<br/>• Prefill + cached S=1 decode<br/>• Per-domain & per-doc tails<br/>• Baseline-relative parity & state sensitivity<br/>• Immutable S0 baseline"]
            Board["Multi-Agent Board<br/>• notes / claims / handoffs<br/>• optimistic base_hash lock"]
            Reload --> Verifier --> Board
        end

        subgraph Serving["Serving Plane (:8000)"]
            direction TB
            API["OpenAI-Compatible API<br/>• /v1/completions<br/>• /v1/chat/completions<br/>• /v1/models"]
            Telemetry["Live TelemetryCollector<br/>• CTXxBATCH histogram<br/>• L1 / TV traffic drift"]
            API --> Telemetry
        end

        Board -. "atomic `amber promote`<br/>(staging isolated from live)" .-> API
        Telemetry -. "`amber target --from-telemetry`" .-> Control
    end

    Agents -- "`amber` CLI<br/>info · profile · pull · eval · promote · emit" --> Control
    Clients -- "HTTP requests" --> API
```

---

## Quickstart

Install Amber:

```bash
pip install amberlib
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

Amber is intentionally narrow and honest about what it does and does not do *today*:

* **Single-GPU focus:** No multi-GPU tensor/pipeline parallelism orchestration yet.
* **Serving concurrency:** `:8000` serves requests through the deployed package's `generate()` (single-request unless your package wraps a continuous-batching engine).
* **Single-step timing:** Timing measures `ms/step` per `(ctx, batch)` shape, not effective `ms/committed_token` for speculative decoding (MTP/EAGLE).
* **Python package slots:** Editable tracked files are `loader.py`, `model.py`, `kernels.py` (agents can still compile inline CUDA via `torch.utils.cpp_extension.load_inline`, but standalone `.cu` files are not tracked as separate slots yet).

---

## Development

### Running Tests

```bash
# Core stdlib tests (no PyTorch required)
python3 -m unittest tests/test_amber_v2.py -v

# Real PyTorch CorpusNLLVerifier + daemon + examples/tiny_lm tests
pytest tests/test_corpus_nll_amber.py -v
```

## Credits

- Resin
- TKCC

## License

MIT — see [`LICENSE`](LICENSE).
