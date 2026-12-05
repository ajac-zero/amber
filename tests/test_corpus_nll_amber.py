"""Real CPU-torch regression tests for Amber CorpusNLLVerifier & Vesper blocking fixes.

Requires actual PyTorch (`torch`), e.g.:
    pytest tests/test_corpus_nll_amber.py -v
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

try:
    import torch
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from amberlib.cli import format_board_summary, format_eval_summary  # noqa: E402
from amberlib.corpus_nll import (  # noqa: E402
    exact_full_vocab_nll,
    load_corpus_split,
    score_runner_on_split,
    sha256_file,
)
from amberlib.daemon import AmberDaemon, DaemonClient  # noqa: E402
from amberlib.printed import encode_bundle_patch  # noqa: E402
from amberlib.verifiers import CorpusNLLVerifier, DistributionVerifier  # noqa: E402


def _write_corpus_json(path: Path, split: str, vocab_size: int = 256) -> str:
    """Create a deterministic multi-domain corpus split JSON with natural non-repeating token transitions."""
    docs = []
    domains = ("code", "prose", "math_instructions")
    for idx in range(6):
        dom = domains[idx % 3]
        # Build predictable-from-prefix Markov-like token stream so stateful models beat stateless/swapped prefixes
        seed_base = (idx + 1) * 17
        toks = [((seed_base + t * (idx + 3)) % (vocab_size - 8)) + 1 for t in range(40)]
        docs.append(
            {
                "doc_id": f"{split}_{dom}_{idx}",
                "domain": dom,
                "split": split,
                "token_ids": toks,
                "num_tokens": len(toks),
                "prefix_len": 20,
                "decode_len": 12,
                "source_url": "https://example.org/test",
                "license": "MIT",
                "revision_sha": "deadbeef",
                "text_sha256": f"hash_{idx}",
            }
        )
    blob = {
        "schema_version": 1,
        "split": split,
        "tokenizer": {
            "model_id": "test/toy",
            "revision_sha": "deadbeef",
            "vocab_size": vocab_size,
            "eos_token_id": 0,
            "pad_token_id": 0,
            "allow_byte_fallback": False,
            "files_sha256": {},
        },
        "documents": docs,
    }
    path.write_text(json.dumps(blob))
    return sha256_file(path)


class _ToyState:
    def __init__(self, vocab_size: int):
        self.pos = 0
        self.k = torch.zeros((1, 4), dtype=torch.float32)  # holds prefix signature
        self.vocab_size = vocab_size


class _StatefulToyRunner:
    """Real CPU-torch runner that mimics S3's static CUDA-graph g_logits buffer and prefix-dependent state."""

    def __init__(
        self,
        vocab_size: int = 256,
        *,
        tail_spike_val: float = 0.0,
        tail_nan: bool = False,
        decode_pos_bug: bool = False,
        stateless_bug: bool = False,
        nll_bias: float = 0.0,
    ):
        self.vocab_size = vocab_size
        self.device = torch.device("cpu")
        self.tail_spike_val = tail_spike_val
        self.tail_nan = tail_nan
        self.decode_pos_bug = decode_pos_bug
        self.stateless_bug = stateless_bug
        self.nll_bias = nll_bias
        # Static output buffer overwritten on every S=1 call (like CUDA-graph g_logits!)
        self._static_last_logits = torch.zeros((1, vocab_size), dtype=torch.float32)

    def _acquire_decode_state(self, b: int = 1):
        assert b == 1
        return _ToyState(self.vocab_size)

    def _step_logits(self, tok_id: int, step_stride: int, pos: int) -> torch.Tensor:
        logits = torch.full((self.vocab_size,), -1.0, dtype=torch.float32)
        # Predict next token accurately using prefix-derived stride (so state really matters!)
        pred = ((tok_id - 1 + step_stride) % (self.vocab_size - 8)) + 1
        logits[pred] = 4.0 - self.nll_bias
        logits[(pred + 1) % (self.vocab_size - 8) + 1] = 1.0
        if self.tail_spike_val > 0.0:
            # Leak massive probability onto vocab tail (invisible to top-5 support re-normalization!)
            logits[self.vocab_size - 1] = self.tail_spike_val
        if self.tail_nan:
            logits[self.vocab_size - 2] = float("nan")
        return logits

    def forward(self, ids: torch.Tensor, state: _ToyState, logits_for: str = "last") -> torch.Tensor:
        b, s = ids.shape
        assert b == 1
        seq = ids[0].tolist()
        # Learn document stride from first two prefix tokens into state.k[0, 0]
        if state.pos == 0 and s >= 2:
            stride = (seq[1] - seq[0]) % (self.vocab_size - 8)
            state.k[0, 0] = float(stride)
        step_stride = 0 if self.stateless_bug else round(float(state.k[0, 0].item()))
        outs = []
        for i, tok in enumerate(seq):
            eff_pos = state.pos + i
            eff_stride = (step_stride + 1) if (self.decode_pos_bug and s == 1) else step_stride
            outs.append(self._step_logits(tok, eff_stride, eff_pos))
        state.pos += s
        if logits_for == "all":
            return torch.stack(outs, dim=0).unsqueeze(0)  # [1, S, V]
        # Overwrite static buffer in place to test aliasing safety!
        self._static_last_logits[0].copy_(outs[-1])
        return self._static_last_logits


@unittest.skipUnless(HAS_TORCH, "requires real PyTorch")
class CorpusNLLRealTorchTests(unittest.TestCase):
    def test_legacy_distribution_verifier_defaults_restored_and_honest_labels(self):
        dv = DistributionVerifier()
        self.assertEqual((dv.max_kl_nats, dv.max_delta_nll, dv.max_mean_regret), (0.05, 0.05, 0.05))
        ref = [
            torch.zeros((4, 1), dtype=torch.long),
            torch.tensor([[[5.0, 2.0, 1.0, 0.0, -1.0]]] * 4),
            torch.arange(5).view(1, 1, 5).expand(4, 1, 5),
        ]
        v = dv.check(ref, ref)
        self.assertTrue(v.passed)
        self.assertIn("cond_topk_kl_nats", v.metrics)
        self.assertIn("ref_top1_cond_delta_nll", v.metrics)

    def test_exact_chunked_full_vocab_nll_matches_cross_entropy(self):
        torch.manual_seed(0)
        V = 2048
        logits = torch.randn(1, 17, V, dtype=torch.bfloat16)
        targets = torch.randint(0, V, (1, 17))
        nlls, bad = exact_full_vocab_nll(logits, targets, vocab_size=V, vocab_chunk_size=384)
        self.assertEqual(bad, 0)
        ref = F.cross_entropy(logits.float().reshape(-1, V), targets.reshape(-1), reduction="none").tolist()
        for a, b in zip(nlls, ref, strict=False):
            self.assertAlmostEqual(a, b, places=4)

    def test_tail_corruption_fools_top5_but_caught_by_corpus_nll(self):
        with tempfile.TemporaryDirectory() as td:
            sp_path = Path(td) / "search.json"
            sha = _write_corpus_json(sp_path, "search", vocab_size=256)
            corpus = load_corpus_split(sp_path, expected_sha256=sha, expected_vocab_size=256)

            base_runner = _StatefulToyRunner(vocab_size=256)
            tail_runner = _StatefulToyRunner(vocab_size=256, tail_spike_val=10.0)

            ref_rep = score_runner_on_split(base_runner, corpus, vocab_chunk_size=64)
            cand_rep = score_runner_on_split(tail_runner, corpus, vocab_chunk_size=64)

            ver = CorpusNLLVerifier(
                max_delta_nll_aggregate=0.02, max_delta_nll_per_domain=0.02, max_delta_nll_per_doc=0.05
            )
            # Baseline vs itself passes cleanly (parity=0, state sensitivity strong)
            v_self = ver.check_report(ref_rep, ref_rep)
            self.assertTrue(v_self.passed, v_self.metrics)

            # Tail spike invisible to top-5 support re-normalization is decisively REJECTED (> +5 nats)!
            v_tail = ver.check_report(ref_rep, cand_rep)
            self.assertFalse(v_tail.passed)
            self.assertGreater(v_tail.metrics["decode_delta_nll"], 4.0)

            # Also verify non-finite tail NaN fails closed immediately
            nan_runner = _StatefulToyRunner(vocab_size=256, tail_nan=True)
            nan_rep = score_runner_on_split(nan_runner, corpus, vocab_chunk_size=64)
            v_nan = ver.check_report(ref_rep, nan_rep)
            self.assertFalse(v_nan.passed)
            self.assertEqual(v_nan.metrics["reason"], "non_finite_logits")

    def test_decode_only_bug_and_stateless_bug_and_hash_tampering_caught(self):
        with tempfile.TemporaryDirectory() as td:
            sp_path = Path(td) / "search.json"
            sha = _write_corpus_json(sp_path, "search", vocab_size=256)
            corpus = load_corpus_split(sp_path, expected_sha256=sha, expected_vocab_size=256)
            ver = CorpusNLLVerifier()

            base_rep = score_runner_on_split(_StatefulToyRunner(256), corpus, vocab_chunk_size=64)
            # 1) Decode-only bug (prefill clean, S=1 decode broken) caught by BOTH decode_delta_nll & parity!
            dec_bug_rep = score_runner_on_split(
                _StatefulToyRunner(256, decode_pos_bug=True), corpus, vocab_chunk_size=64
            )
            v_dec = ver.check_report(base_rep, dec_bug_rep)
            self.assertFalse(v_dec.passed)
            self.assertGreater(v_dec.metrics["parity_agg_abs_diff"], 1.0)

            # 2) Stateless runner caught by state_sensitivity!
            stateless_rep = score_runner_on_split(
                _StatefulToyRunner(256, stateless_bug=True), corpus, vocab_chunk_size=64
            )
            v_st = ver.check_report(stateless_rep, stateless_rep)
            self.assertFalse(v_st.passed)
            self.assertTrue(any("wrong_prefix_delta" in r for r in v_st.metrics["failure_reasons"]))

            # 3) Corpus SHA-256 mismatch fails closed!
            bad_rep = dict(base_rep, corpus_sha256="0" * 64)
            v_sha = ver.check_report(base_rep, bad_rep)
            self.assertFalse(v_sha.passed)
            self.assertEqual(v_sha.metrics["reason"], "corpus_sha256_mismatch")

    def test_daemon_immutable_original_baseline_across_promote_and_restart_with_corpus_nll(self):
        """Proves Vesper B4 fix: promote() + restart() NEVER overwrites the frozen original S0 baseline!"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            s_path = tdp / "search.json"
            h_path = tdp / "heldout.json"
            s_sha = _write_corpus_json(s_path, "search", vocab_size=128)
            h_sha = _write_corpus_json(h_path, "heldout", vocab_size=128)

            pkg_files = {
                "manifest.json": json.dumps(
                    {
                        "name": "toy_corpus_nll_model",
                        "checkpoint": "org/toy",
                        "target_gpu": "CPU",
                        "keys": [[16, 1]],
                        "verifier": "corpus_nll",
                        "corpus_splits": {"search": str(s_path), "heldout": str(h_path)},
                        "corpus_sha256": {"search": s_sha, "heldout": h_sha},
                        "max_delta_nll_aggregate": 0.02,
                        "max_delta_nll_per_domain": 0.02,
                        "max_delta_nll_per_doc": 0.05,
                        "architecture": {"vocab_size": 128},
                    }
                ),
                "loader.py": (
                    "def load_weights(*, checkpoint, cache_dir, device='cpu', manifest=None):\n"
                    "    return {'vocab_size': 128}\n"
                ),
                "kernels.py": "NLL_BIAS = 0.0\nSLEEP_S = 0.004\n",
                "model.py": (
                    "import time, torch\n"
                    "class _S:\n"
                    "    def __init__(self):\n"
                    "        self.pos = 0\n"
                    "        self.k = torch.zeros((1, 4), dtype=torch.float32)\n"
                    "class _R:\n"
                    "    def __init__(self, weights, kernels, manifest):\n"
                    "        self.w, self.kernels, self.m = weights, kernels, manifest\n"
                    "        self.device = torch.device('cpu')\n"
                    "        self.V = weights['vocab_size']\n"
                    "        self._buf = torch.zeros((1, self.V), dtype=torch.float32)\n"
                    "    def _acquire_decode_state(self, b=1): return _S()\n"
                    "    def forward(self, ids, state, logits_for='last'):\n"
                    "        seq = ids[0].tolist()\n"
                    "        if state.pos == 0 and len(seq) >= 2:\n"
                    "            state.k[0, 0] = float((seq[1] - seq[0]) % (self.V - 8))\n"
                    "        st = int(round(float(state.k[0, 0].item())))\n"
                    "        bias = float(self.kernels.NLL_BIAS)\n"
                    "        outs = []\n"
                    "        for tok in seq:\n"
                    "            lg = torch.full((self.V,), -1.0, dtype=torch.float32)\n"
                    "            pred = ((tok - 1 + st) % (self.V - 8)) + 1\n"
                    "            lg[pred] = 4.0 - bias\n"
                    "            outs.append(lg)\n"
                    "        state.pos += len(seq)\n"
                    "        if logits_for == 'all': return torch.stack(outs, 0).unsqueeze(0)\n"
                    "        self._buf[0].copy_(outs[-1])\n"
                    "        return self._buf\n"
                    "    def teacher_forced(self, prompts, steps, ref):\n"
                    "        return [torch.zeros((steps, len(prompts)), dtype=torch.long), torch.zeros((steps, len(prompts), 5)), torch.zeros((steps, len(prompts), 5), dtype=torch.long)]\n"
                    "    def make_timed(self, prompts, decode_steps):\n"
                    "        fn = lambda: time.sleep(float(self.kernels.SLEEP_S))\n"
                    "        fn.reset = lambda _n=0: None\n"
                    "        return fn\n"
                    "def build_runner(*, weights, kernels, manifest): return _R(weights, kernels, manifest)\n"
                ),
            }

            daemon = AmberDaemon(
                host="127.0.0.1",
                control_port=0,
                serve_port=0,
                state_dir=tdp / "state",
                require_base_hash=False,
                redact_heldout=False,
            )
            daemon.start_background()
            try:
                c = DaemonClient(f"http://127.0.0.1:{daemon.control_port}")
                dep = c.deploy(files=pkg_files)
                s0_rev = dep["deployed"]["revision"]
                s0_nll = dep["baseline"]["baseline_corpus_nll"]["search"]["decode_nll"]

                # Patch 1: faster + slight NLL degradation (+0.012 nats, within 0.02 limit) -> ACCEPTED
                r1 = c.evaluate(
                    "p1_slight_drift", encode_bundle_patch({"kernels.py": "NLL_BIAS = 0.014\nSLEEP_S = 0.002\n"})
                )
                self.assertEqual(r1["status"], "accepted", r1)

                # Promote Patch 1, then Restart daemon!
                c.promote()
                rst = c.restart()
                # MUST boot baseline from immutable original S0, NOT promoted rev!
                self.assertEqual(rst["baseline_revision"], s0_rev)
                self.assertEqual(rst["committed"], ["p1_slight_drift"])
                assert daemon.state.eng is not None
                self.assertAlmostEqual(
                    daemon.state.eng.corpus_ref["search"]["cached_decode"]["aggregate_nll"], s0_nll, places=5
                )

                # Patch 2: NLL_BIAS=0.055 -> +0.0256 vs frozen S0 (>0.02 -> REJECTED), whereas vs Patch 1 it would only
                # be +0.0191 (<0.02 -> would have cheated past if promote+restart had silently reset baseline!).
                r2 = c.evaluate(
                    "p2_chained_drift", encode_bundle_patch({"kernels.py": "NLL_BIAS = 0.055\nSLEEP_S = 0.001\n"})
                )
                self.assertEqual(r2["status"], "rejected_numerics", r2)
                self.assertGreater(r2["verdicts"]["tolerant"]["decode_delta_nll"], 0.02)

                # Verify UX fixes: relative parity limits exposed, rich board entries, compact formatters!
                tol2 = r2["verdicts"]["tolerant"]
                self.assertIn("parity_agg_baseline", tol2)
                self.assertIn("parity_agg_limit", tol2)
                self.assertIn("parity_max_doc_baseline", tol2)
                self.assertIn("parity_max_doc_limit", tol2)
                self.assertAlmostEqual(tol2["parity_agg_limit"], tol2["parity_agg_baseline"] + 0.01, places=6)
                self.assertAlmostEqual(tol2["parity_max_doc_limit"], tol2["parity_max_doc_baseline"] + 0.03, places=6)

                s1_txt = format_eval_summary(r1)
                self.assertIn("[amber eval] p1_slight_drift -> ACCEPTED", s1_txt)
                self.assertIn("vs baseline:", s1_txt)
                self.assertIn("[base ", s1_txt)

                s2_txt = format_eval_summary(r2)
                self.assertIn("[amber eval] p2_chained_drift -> REJECTED_NUMERICS", s2_txt)
                self.assertIn("failures:", s2_txt)
                self.assertIn("agg_delta_nll", s2_txt)

                board = c.board_entries(limit=10)
                self.assertEqual(len(board), 2)
                b1, b2 = board[0], board[1]
                self.assertIsNotNone(b1["timings_ms"])
                self.assertIsNotNone(b1["gain_vs_baseline_pct"])
                self.assertEqual(b1["failure_reasons"], [])
                self.assertGreater(b2["decode_delta_nll"], 0.02)
                self.assertTrue(any("agg_delta_nll" in r for r in b2["failure_reasons"]))
                self.assertIsNotNone(b2["parity_max_doc_limit"])

                bt = format_board_summary(board)
                self.assertIn("#1 p1_slight_drift", bt)
                self.assertIn("#2 p2_chained_drift", bt)
                self.assertIn("FAIL=", bt)
            finally:
                daemon.stop()

    def test_relative_parity_failure_reason_shows_baseline_plus_margin(self):
        with tempfile.TemporaryDirectory() as td:
            sp_path = Path(td) / "search.json"
            sha = _write_corpus_json(sp_path, "search", vocab_size=256)
            corpus = load_corpus_split(sp_path, expected_sha256=sha, expected_vocab_size=256)
            ver = CorpusNLLVerifier()
            base_rep = score_runner_on_split(_StatefulToyRunner(256), corpus, vocab_chunk_size=64)
            # Inject a nonzero baseline parity floor (e.g. 0.0216 / 0.0745) and test relative ceiling
            base_rep["prefill_decode_parity"]["aggregate_abs_diff"] = 0.0216
            base_rep["prefill_decode_parity"]["max_per_doc_abs_diff"] = 0.0745
            cand_ok = json.loads(json.dumps(base_rep))
            cand_ok["prefill_decode_parity"]["aggregate_abs_diff"] = 0.0290  # <= 0.0316 -> PASS
            cand_ok["prefill_decode_parity"]["max_per_doc_abs_diff"] = 0.0950  # <= 0.1045 -> PASS
            v_ok = ver.check_report(base_rep, cand_ok)
            self.assertTrue(v_ok.passed, v_ok.metrics)
            self.assertAlmostEqual(v_ok.metrics["parity_agg_limit"], 0.0316, places=6)
            self.assertAlmostEqual(v_ok.metrics["parity_max_doc_limit"], 0.1045, places=6)
            bud = ver.budget(v_ok.metrics)
            self.assertIn("parity_agg_abs_diff", bud)
            self.assertIn("parity_max_doc_abs_diff", bud)

            cand_bad = json.loads(json.dumps(base_rep))
            cand_bad["prefill_decode_parity"]["max_per_doc_abs_diff"] = 0.1200  # > 0.1045 -> FAIL
            v_bad = ver.check_report(base_rep, cand_bad)
            self.assertFalse(v_bad.passed)
            self.assertTrue(
                any("parity_doc(0.1200>0.1045 [base 0.0745+0.03])" in r for r in v_bad.metrics["failure_reasons"]),
                v_bad.metrics["failure_reasons"],
            )

    def test_examples_tiny_lm_end_to_end_quickstart(self):
        """Verifies the public README 60-second examples/tiny_lm walkthrough stays green."""
        example_dir = REPO_ROOT / "examples" / "tiny_lm"
        self.assertTrue((example_dir / "manifest.json").is_file())
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            daemon = AmberDaemon(
                host="127.0.0.1",
                control_port=0,
                serve_port=0,
                state_dir=tdp / "state",
                require_base_hash=True,
                redact_heldout=True,
            )
            daemon.start_background()
            try:
                c = DaemonClient(f"http://127.0.0.1:{daemon.control_port}")
                c.deploy(package_dir=str(example_dir))
                base_hash = c.get_source()["source_hash"]

                # Buggy tail candidate must be REJECTED
                buggy_src = (example_dir / "candidates" / "buggy_tail" / "kernels.py").read_text()
                r_bad = c.evaluate("buggy_tail", encode_bundle_patch({"kernels.py": buggy_src}), base_hash=base_hash)
                self.assertEqual(r_bad["status"], "rejected_numerics", r_bad)
                self.assertGreater(r_bad["verdicts"]["tolerant"]["decode_delta_nll"], 1.0)

                # Clean vectorized candidate must be ACCEPTED
                fast_src = (example_dir / "candidates" / "fast_fused" / "kernels.py").read_text()
                r_ok = c.evaluate("fast_fused", encode_bundle_patch({"kernels.py": fast_src}), base_hash=base_hash)
                self.assertEqual(r_ok["status"], "accepted", r_ok)
                self.assertAlmostEqual(r_ok["verdicts"]["tolerant"]["decode_delta_nll"], 0.0, places=3)
                self.assertGreater(r_ok["gain_vs_baseline_pct"], 10.0)

                # Emit standalone package and run run.py in a clean subprocess with no amberlib on PYTHONPATH
                emit_dir = tdp / "emitted"
                emitted = c.emit(str(emit_dir))
                self.assertIn("run.py", emitted["files"])
                run_py = emit_dir / "run.py"
                self.assertTrue(run_py.is_file())
                self.assertFalse(any("amberlib" in ln for ln in run_py.read_text().splitlines() if "import" in ln))
                env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
                proc = subprocess.run(
                    [sys.executable, str(run_py), "--prompt-ids", "5,7,9,11,5,7", "--max-tokens", "6"],
                    cwd=str(emit_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                out = json.loads(proc.stdout)
                self.assertEqual(out["prompt_tokens"], 6)
                self.assertEqual(len(out["output_ids"]), 6)
            finally:
                daemon.stop()


if __name__ == "__main__":
    unittest.main()
