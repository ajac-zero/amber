"""Unit & live two-plane HTTP integration tests for model-agnostic Amber (`amberd` + `amber`).

Runs cleanly on CPU without GPU or torch by injecting a minimal tensor shim into sys.modules["torch"],
exercising the exact production DistributionVerifier, TelemetryCollector, PrintedPackage, Engine,
AmberDaemon (Control Plane + Serving Plane HTTP servers), DaemonClient, and CLI code paths.
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import types
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from amberlib.cli import _load_eval_source, _parse_shapes, build_daemon_parser, build_parser  # noqa: E402
from amberlib.daemon import AmberDaemon, DaemonClient  # noqa: E402
from amberlib.plugins import REGISTRY  # noqa: E402
from amberlib.printed import decode_bundle_patch, encode_bundle_patch  # noqa: E402
from amberlib.telemetry import TelemetryCollector, total_variation_distance  # noqa: E402
from amberlib.verifiers import DistributionVerifier  # noqa: E402


class _FakeTensor:
    """Minimal numeric tensor supporting ops used by Engine, BitExactVerifier, and DistributionVerifier."""

    def __init__(self, data, *, is_float: bool = True, ptr: int | None = None):
        self._data = data
        self._is_float = is_float
        self._ptr = id(self) if ptr is None else ptr

    def _flat(self, x=None):
        x = self._data if x is None else x
        if isinstance(x, list):
            out = []
            for item in x:
                out.extend(self._flat(item))
            return out
        return [x]

    def _map(self, fn, x=None):
        x = self._data if x is None else x
        if isinstance(x, list):
            return [self._map(fn, item) for item in x]
        return fn(x)

    def _zip(self, fn, a, b):
        if isinstance(a, list) and isinstance(b, list):
            if len(a) == 1 and len(b) > 1:
                return [self._zip(fn, a[0], y) for y in b]
            if len(b) == 1 and len(a) > 1:
                return [self._zip(fn, x, b[0]) for x in a]
            return [self._zip(fn, x, y) for x, y in zip(a, b, strict=False)]
        if isinstance(a, list):
            return [self._zip(fn, x, b) for x in a]
        if isinstance(b, list):
            return [self._zip(fn, a, y) for y in b]
        return fn(a, b)

    @property
    def shape(self):
        sh = []
        cur = self._data
        while isinstance(cur, list):
            sh.append(len(cur))
            cur = cur[0] if cur else None
        return tuple(sh)

    def new_zeros(self, shape):
        def build(dims):
            if not dims:
                return 0.0
            return [build(dims[1:]) for _ in range(dims[0])]

        return _FakeTensor(build(shape), is_float=True)

    def clone(self):
        return _FakeTensor(self._map(lambda v: v), is_float=self._is_float)

    def float(self):
        return _FakeTensor(self._map(float), is_float=True)

    def exp(self):
        return _FakeTensor(self._map(math.exp), is_float=True)

    def abs(self):
        return _FakeTensor(self._map(abs), is_float=self._is_float)

    def max(self):
        return max(self._flat())

    def mean(self):
        f = self._flat()
        return sum(f) / max(1, len(f))

    def all(self):
        return all(self._flat())

    def numel(self):
        return len(self._flat())

    def data_ptr(self):
        return self._ptr

    def is_floating_point(self):
        return self._is_float

    def unsqueeze(self, dim):
        assert dim == -1
        return _FakeTensor(self._map(lambda v: [v]), is_float=self._is_float)

    def clamp_min(self, lo):
        return _FakeTensor(self._map(lambda v: max(lo, v)), is_float=self._is_float)

    def __sub__(self, other):
        b = other._data if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._zip(lambda x, y: x - y, self._data, b), is_float=True)

    def __add__(self, other):
        b = other._data if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._zip(lambda x, y: x + y, self._data, b), is_float=True)

    def __mul__(self, other):
        b = other._data if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._zip(lambda x, y: x * y, self._data, b), is_float=True)

    def __ne__(self, other):
        b = other._data if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._zip(lambda x, y: x != y, self._data, b), is_float=False)

    def __eq__(self, other):
        if not isinstance(other, _FakeTensor):
            return False
        return _FakeTensor(self._zip(lambda x, y: x == y, self._data, other._data), is_float=False)

    def __getitem__(self, idx):
        if isinstance(idx, tuple) and idx[0] is Ellipsis:
            k = idx[1]

            def pick(x):
                if isinstance(x, list) and x and not isinstance(x[0], list):
                    return x[k]
                return [pick(item) for item in x]

            return _FakeTensor(pick(self._data), is_float=self._is_float)
        raise NotImplementedError(f"unsupported index {idx!r}")

    def sum(self, dim=None):
        if dim == -1:

            def red(x):
                if isinstance(x, list) and x and not isinstance(x[0], list):
                    return sum(x)
                return [red(item) for item in x]

            return _FakeTensor(red(self._data), is_float=self._is_float)
        return sum(self._flat())

    def any(self, dim=None):
        if dim == -1:

            def red(x):
                if isinstance(x, list) and x and not isinstance(x[0], list):
                    return any(x)
                return [red(item) for item in x]

            return _FakeTensor(red(self._data), is_float=False)
        return any(self._flat())


def _logsumexp(t: _FakeTensor, dim: int = -1, keepdim: bool = False) -> _FakeTensor:
    assert dim == -1

    def lse(x):
        if isinstance(x, list) and x and not isinstance(x[0], list):
            m = max(x)
            val = m + math.log(sum(math.exp(v - m) for v in x))
            return [val] if keepdim else val
        return [lse(item) for item in x]

    return _FakeTensor(lse(t._data), is_float=True)


def _make_fake_torch() -> types.ModuleType:
    mod: Any = types.ModuleType("torch")
    mod.equal = lambda a, b: a._data == b._data
    mod.isfinite = lambda a: _FakeTensor(a._map(lambda v: math.isfinite(float(v))), is_float=False)
    mod.logsumexp = _logsumexp
    mod.where = lambda cond, x, y: _FakeTensor(
        cond._zip(lambda c, pair: pair[0] if c else pair[1], cond._data, x._zip(lambda a, b: (a, b), x._data, y._data)),
        is_float=True,
    )
    mod.cuda = types.SimpleNamespace(synchronize=lambda *_a, **_kw: None, is_available=lambda: False)
    mod.FakeTensor = _FakeTensor
    return mod


def _make_toy_package_files() -> dict[str, str]:
    manifest = json.dumps(
        {
            "name": "toy_external_llm",
            "checkpoint": "org/toy-external-model",
            "target_gpu": "CPU_TEST",
            "keys": [[256, 1], [1024, 4]],
            "guard_splits": ["skewed_routing"],
            "verifier": "distribution",
            "max_kl_nats": 0.05,
            "max_delta_nll": 0.05,
            "max_mean_regret": 0.05,
            "verify_steps": 4,
            "architecture": {"vocab_size": 1000},
        },
        indent=2,
    )
    loader = (
        "def load_weights(*, checkpoint, cache_dir, device='cpu', manifest=None):\n"
        "    return {'layout': 'baseline', 'delay_scale': 1.0}\n"
    )
    kernels = "SLEEP_S = 0.0020\nLOGIT_SHIFT = 0.0\nGUARD_BROKEN = False\n"
    model = (
        "import time, torch\n"
        "class ToyRunner:\n"
        "    def __init__(self, weights, kernels, manifest):\n"
        "        self.weights = weights\n"
        "        self.kernels = kernels\n"
        "        self.manifest = manifest\n"
        "    def teacher_forced(self, prompts, steps, ref):\n"
        "        b = len(prompts)\n"
        "        sh = float(getattr(self.kernels, 'LOGIT_SHIFT', 0.0))\n"
        "        # Detect skewed_routing by repeated tokens\n"
        "        is_skew = len(set(prompts[0][:32])) <= 16\n"
        "        if is_skew and getattr(self.kernels, 'GUARD_BROKEN', False):\n"
        "            sh += 8.0\n"
        "        args = [[0 for _ in range(b)] for _ in range(steps)]\n"
        "        vals = [[[10.0 - sh, 8.0, 6.0, 4.0, 2.0] for _ in range(b)] for _ in range(steps)]\n"
        "        ids = [[[0, 1, 2, 3, 4] for _ in range(b)] for _ in range(steps)]\n"
        "        return [torch.FakeTensor(args, is_float=False), torch.FakeTensor(vals, is_float=True), torch.FakeTensor(ids, is_float=False)]\n"
        "    def make_timed(self, prompts, decode_steps):\n"
        "        # 1024x4 takes 2x longer than 256x1 so target re-weighting visibly shifts score_ms!\n"
        "        scale = 2.0 if len(prompts) >= 4 else 1.0\n"
        "        def fn():\n"
        "            time.sleep(float(self.kernels.SLEEP_S) * float(self.weights['delay_scale']) * scale)\n"
        "        fn.reset = lambda _n=0: None\n"
        "        return fn\n"
        "    def generate(self, prompt_ids, max_tokens=16, temperature=0.0):\n"
        "        out = [42] * min(max_tokens, 4)\n"
        "        return {'token_ids': out, 'text': f'ok layout={self.weights[\"layout\"]}', 'prompt_tokens': len(prompt_ids), 'output_tokens': len(out), 'ttft_ms': 12.5, 'tpot_ms': 3.2}\n"
        "def build_runner(*, weights, kernels, manifest):\n"
        "    return ToyRunner(weights, kernels, manifest)\n"
        "def rebind_runner(runner, *, weights, kernels, manifest):\n"
        "    runner.weights = weights\n"
        "    runner.kernels = kernels\n"
        "    runner.manifest = manifest\n"
    )
    return {"manifest.json": manifest, "loader.py": loader, "kernels.py": kernels, "model.py": model}


class AmberV2AgnosticTests(unittest.TestCase):
    def test_amber_is_completely_model_agnostic(self):
        self.assertEqual(sorted(REGISTRY.keys()), ["printed_llm"])
        src_text = "\n".join(p.read_text() for p in (REPO_ROOT / "src" / "amberlib").rglob("*.py"))
        for forbidden in ("Qwen4", "Gemma4Edge", "Chronos2", "PandaODE", "PoseidonPDE"):
            self.assertNotIn(forbidden, src_text)

    def test_distribution_verifier_allows_single_outlier_and_catches_real_drift(self):
        fake_torch = _make_fake_torch()
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            ver = DistributionVerifier(max_kl_nats=0.05, max_delta_nll=0.05, max_mean_regret=0.05)
            # 10 positions: 9 exact, 1 single outlier with 2.5 logit diff (would fail max_top5_logit_diff <= 1.0!)
            ref_arg = _FakeTensor([[0]] * 10, is_float=False)
            ref_val = _FakeTensor([[[10.0, 8.0, 6.0, 4.0, 2.0]]] * 10, is_float=True)
            ref_ids = _FakeTensor([[[0, 1, 2, 3, 4]]] * 10, is_float=False)

            cand_rows = [[[10.0, 8.0, 6.0, 4.0, 2.0]]] * 9 + [[[10.0, 8.0, 6.0, 4.0, 4.5]]]
            cand_val = _FakeTensor(cand_rows, is_float=True)
            v_ok = ver.check([ref_arg, ref_val, ref_ids], [ref_arg, cand_val, ref_ids])
            self.assertTrue(v_ok.passed)
            self.assertGreater(v_ok.metrics["max_top5_logit_diff"], 2.0)
            self.assertLess(v_ok.metrics["mean_kl_nats"], 0.01)

            # Shift invariance: adding +100 to every candidate logit yields identical KL and delta-NLL
            v_shifted = ver.check([ref_arg, ref_val, ref_ids], [ref_arg, cand_val + 100.0, ref_ids])
            self.assertAlmostEqual(v_ok.metrics["mean_kl_nats"], v_shifted.metrics["mean_kl_nats"], places=5)
            self.assertAlmostEqual(v_ok.metrics["mean_delta_nll"], v_shifted.metrics["mean_delta_nll"], places=5)

            # Genuinely broken model (top-1 drops below #2 everywhere) is rejected cleanly
            bad_arg = _FakeTensor([[1]] * 10, is_float=False)
            bad_val = _FakeTensor([[[5.0, 10.0, 6.0, 4.0, 2.0]]] * 10, is_float=True)
            v_bad = ver.check([ref_arg, ref_val, ref_ids], [bad_arg, bad_val, ref_ids])
            self.assertFalse(v_bad.passed)
            self.assertGreater(v_bad.metrics["mean_kl_nats"], 1.0)

    def test_telemetry_drift_detection_and_promotion_reset(self):
        tc = TelemetryCollector(drift_threshold=0.20, min_samples_for_drift=4)
        tc.configure_keys([(256, 1), (1024, 4)], initial_target={"256x1": 0.9, "1024x4": 0.1})
        # Traffic matches initial target -> low drift
        for _ in range(4):
            tc.record(prompt_tokens=200, output_tokens=32, concurrency=1, ttft_ms=15.0, tpot_ms=3.0)
        s1 = tc.snapshot()
        self.assertFalse(s1["needs_optimization"])
        self.assertLess(s1["drift_score"], 0.20)

        # Traffic shifts heavily to long-context C=4 -> drift triggers!
        tc.clear_window()
        for _ in range(6):
            tc.record(prompt_tokens=1200, output_tokens=64, concurrency=4, ttft_ms=45.0, tpot_ms=6.0)
        s2 = tc.snapshot()
        self.assertTrue(s2["needs_optimization"])
        self.assertGreaterEqual(s2["drift_score"], 0.80)
        self.assertEqual(s2["live_distribution"], {"1024x4": 1.0})

        # Promoting an engine specialized for live traffic resets drift to 0.0!
        tc.mark_promoted(s2["live_distribution"], name="live_c4")
        s3 = tc.snapshot()
        self.assertFalse(s3["needs_optimization"])
        self.assertEqual(s3["drift_score"], 0.0)
        self.assertEqual(total_variation_distance({"a": 1.0}, {"b": 1.0}), 1.0)

        # Log-scale nearest-key distance: 1024x1 maps to 1024x1 when available (not collapsed to 256x1)
        tc2 = TelemetryCollector()
        tc2.configure_keys([(256, 1), (1024, 1), (1024, 4)])
        tc2.record(prompt_tokens=1024, output_tokens=8, concurrency=1, ttft_ms=10.0, tpot_ms=2.0)
        self.assertEqual(tc2.snapshot()["live_distribution"], {"1024x1": 1.0})

    def test_cli_parsers_and_helpers(self):
        dp = build_daemon_parser()
        da = dp.parse_args(["--port", "9000", "--serve-port", "8001"])
        self.assertEqual((da.port, da.serve_port), (9000, 8001))
        self.assertTrue(da.require_base)
        self.assertTrue(da.redact_heldout)
        da_off = dp.parse_args(["--no-require-base", "--no-redact-heldout"])
        self.assertFalse(da_off.require_base)
        self.assertFalse(da_off.redact_heldout)
        cp = build_parser()
        ca = cp.parse_args(["eval", "--files", "kernels.py", "--name", "k1"])
        self.assertEqual(ca.mode, "tolerant")
        self.assertEqual(_parse_shapes("4096x16:0.8, 512x16:0.2"), {"4096x16": 0.8, "512x16": 0.2})
        vb = cp.parse_args(["verify-bench", "--cmd", "echo ok"])
        self.assertEqual(vb.cmd, "verify-bench")
        self.assertEqual(vb.bench_cmd, "echo ok")
        with tempfile.TemporaryDirectory() as td:
            kp = Path(td) / "kernels.py"
            kp.write_text("X = 1\n")
            self.assertEqual(decode_bundle_patch(_load_eval_source(None, [kp])), {"kernels.py": "X = 1\n"})

    def test_live_two_plane_daemon_end_to_end(self):
        """Full end-to-end HTTP test: blank boot -> deploy -> serve -> drift -> target -> eval (A+B) -> promote -> bench -> rollback -> emit."""
        fake_torch = _make_fake_torch()
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.dict(sys.modules, {"torch": fake_torch}),
            mock.patch("amberlib.engine.DRIFT_LIMIT_PCT", 25.0),
        ):
            daemon = AmberDaemon(
                host="127.0.0.1",
                control_port=0,
                serve_port=0,
                state_dir=Path(td) / "state",
                drift_threshold=0.25,
                min_samples_for_drift=4,
                require_base_hash=False,
                redact_heldout=False,
            )
            daemon.start_background()
            try:
                ctrl = DaemonClient(f"http://127.0.0.1:{daemon.control_port}")
                serve_url = f"http://127.0.0.1:{daemon.serve_port}"

                # 1) Blank daemon: zero models deployed, serving plane returns 503
                info0 = ctrl.info()
                self.assertIsNone(info0["deployed"])
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(serve_url + "/health", timeout=5)
                self.assertEqual(ctx.exception.code, 503)

                # 2) Agent deploys an external 4-file model package over HTTP
                files = _make_toy_package_files()
                dep = ctrl.deploy(files=files)
                self.assertEqual(dep["deployed"]["name"], "toy_external_llm")

                # 3) Serving plane is immediately live on /v1/models, /v1/completions, /v1/chat/completions
                models = json.loads(urllib.request.urlopen(serve_url + "/v1/models", timeout=5).read())
                self.assertEqual(models["data"][0]["id"], "toy_external_llm")

                def post_serve(path, payload):
                    req = urllib.request.Request(
                        serve_url + path,
                        data=json.dumps(payload).encode(),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    return json.loads(urllib.request.urlopen(req, timeout=5).read())

                r_chat = post_serve(
                    "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}
                )
                self.assertIn("layout=baseline", r_chat["choices"][0]["message"]["content"])

                # Send 5 long-context requests to trigger live telemetry drift from uniform (50/50) -> 1024x4!
                for _ in range(5):
                    post_serve("/v1/completions", {"prompt": [7] * 1024, "max_tokens": 4})

                tel = ctrl.telemetry()
                self.assertGreaterEqual(tel["recent_requests"], 5)
                self.assertTrue(tel["needs_optimization"])

                # 4) Agent locks target onto live telemetry AND tests explicit batch override
                t_live = ctrl.set_target(from_telemetry=True, name="hourly_drift")
                self.assertEqual(t_live["source"], "telemetry")
                t_batch = ctrl.set_target(weights={"1024x4": 0.9, "256x1": 0.1}, name="nightly_batch")
                self.assertEqual(t_batch["source"], "explicit")

                # 5) Tier-A fast kernel patch (speeds up 2x, tiny harmless shift) -> accepted!
                r_fast = ctrl.evaluate(
                    "fast_kernels",
                    encode_bundle_patch({"kernels.py": "SLEEP_S = 0.0010\nLOGIT_SHIFT = 0.05\nGUARD_BROKEN = False\n"}),
                )
                self.assertEqual(r_fast["status"], "accepted")
                self.assertEqual(r_fast["reload_tier"], "fast")
                self.assertIn("per_key", r_fast["verdicts"]["tolerant"])
                self.assertIn("256x1/search", r_fast["verdicts"]["tolerant"]["per_key"])
                self.assertIsNotNone(r_fast["incumbent_before_ms"])
                self.assertGreater(r_fast["incumbent_before_ms"], r_fast["incumbent_ms"])

                # Guard-breaking patch -> rejected_guard with per-key guard diagnostics & clean rollback
                r_guard = ctrl.evaluate(
                    "bad_guard",
                    encode_bundle_patch({"kernels.py": "SLEEP_S = 0.0002\nLOGIT_SHIFT = 0.05\nGUARD_BROKEN = True\n"}),
                )
                self.assertEqual(r_guard["status"], "rejected_guard")
                self.assertIn("per_key", r_guard["verdicts"]["guard"]["tolerant"])

                # 5b) Multi-agent collaboration board: post/list notes, pull winning source, stale-base guard!
                n1 = ctrl.post_note("Taking Tier-B loader repack", agent="kestrel_1", kind="claim", tags=["loader"])
                self.assertEqual(n1["id"], 1)
                self.assertEqual(ctrl.list_notes(kind="claim")[0]["agent"], "kestrel_1")
                src_snap = ctrl.get_source()
                cur_hash = src_snap["source_hash"]
                self.assertIn("SLEEP_S = 0.0010", src_snap["files"]["kernels.py"])
                stale = ctrl.evaluate(
                    "stale_attempt",
                    encode_bundle_patch({"kernels.py": "SLEEP_S = 0.0008\nLOGIT_SHIFT = 0.0\nGUARD_BROKEN = False\n"}),
                    base_hash="000000000000",
                )
                self.assertEqual(stale["status"], "rejected_stale_base")
                self.assertEqual(stale["current_source_hash"], cur_hash)

                # 5c) Explicit `amber restart` replays committed stack cleanly!
                rst = ctrl.restart()
                self.assertTrue(rst["restarted"])
                self.assertEqual(rst["committed"], ["fast_kernels"])

                # 6) Tier-B structural loader.py repack (speeds up another 2x) -> accepted to STAGING!
                r_struct = ctrl.evaluate(
                    "repack_weights",
                    encode_bundle_patch(
                        {
                            "loader.py": (
                                "def load_weights(*, checkpoint, cache_dir, device='cpu', manifest=None):\n"
                                "    return {'layout': 'repacked_v2', 'delay_scale': 0.5}\n"
                            )
                        }
                    ),
                )
                self.assertEqual(r_struct["status"], "accepted")
                self.assertEqual(r_struct["reload_tier"], "structural")
                self.assertIsNotNone(r_struct["gain_vs_baseline_pct"])
                self.assertGreater(r_struct["gain_vs_baseline_pct"], 50.0)

                # 6b) Vesper B5 check: BEFORE promote(), live :8000 MUST STILL serve layout=baseline (staging isolated!)
                r_before_promo = post_serve("/v1/completions", {"prompt": "hello", "max_tokens": 4})
                self.assertIn("layout=baseline", r_before_promo["choices"][0]["text"])
                st_before = ctrl.status()
                self.assertTrue(st_before["unpromoted_staging_changes"])
                self.assertEqual(st_before["promoted_patches"], [])
                self.assertEqual(st_before["committed"], ["fast_kernels", "repack_weights"])

                # 7) Promote winning stack -> live serving NOW reports layout=repacked_v2 and resets drift!
                promo = ctrl.promote()
                self.assertEqual(promo["promoted"]["committed_patches"], ["fast_kernels", "repack_weights"])
                r_live = post_serve("/v1/completions", {"prompt": "hello", "max_tokens": 4})
                self.assertIn("layout=repacked_v2", r_live["choices"][0]["text"])

                # 8) Outer benchmark verification hook against live AMBER_SERVE_URL
                bench = ctrl.verify_bench(
                    cmd="python3 -c \"import os, urllib.request; d=urllib.request.urlopen(os.environ['AMBER_SERVE_URL']+'/v1/models').read(); assert b'toy_external_llm' in d\""
                )
                self.assertTrue(bench["passed"])

                # 9) Emit standalone package with zero Amber dependency
                emitted = ctrl.emit(str(Path(td) / "exported"))
                self.assertIn("repacked_v2", (Path(emitted["emitted_dir"]) / "loader.py").read_text())

                # 10) Rollback restores baseline layout cleanly while keeping S0 baseline immutable!
                rb = ctrl.rollback()
                self.assertIn("rolled_back_to", rb)
                r_after_rb = post_serve("/v1/completions", {"prompt": "hello", "max_tokens": 4})
                self.assertIn("layout=baseline", r_after_rb["choices"][0]["text"])
            finally:
                daemon.stop()

    def test_strict_base_hash_and_heldout_redaction(self):
        fake_torch = _make_fake_torch()
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.dict(sys.modules, {"torch": fake_torch}),
            mock.patch("amberlib.engine.DRIFT_LIMIT_PCT", 25.0),
        ):
            daemon = AmberDaemon(
                host="127.0.0.1",
                control_port=0,
                serve_port=0,
                state_dir=Path(td) / "state",
                require_base_hash=True,
                redact_heldout=True,
            )
            daemon.start_background()
            try:
                ctrl = DaemonClient(f"http://127.0.0.1:{daemon.control_port}")
                ctrl.deploy(files=_make_toy_package_files())
                cur_hash = ctrl.get_source()["source_hash"]

                # Missing base_hash is rejected when require_base_hash=True!
                r_missing = ctrl.evaluate(
                    "no_base",
                    encode_bundle_patch({"kernels.py": "SLEEP_S = 0.0010\nLOGIT_SHIFT = 0.0\nGUARD_BROKEN = False\n"}),
                )
                self.assertEqual(r_missing["status"], "rejected_stale_base")

                # Valid base_hash succeeds and redacts heldout_verdicts while logging full metrics on disk!
                r_ok = ctrl.evaluate(
                    "with_base",
                    encode_bundle_patch({"kernels.py": "SLEEP_S = 0.0010\nLOGIT_SHIFT = 0.0\nGUARD_BROKEN = False\n"}),
                    base_hash=cur_hash,
                )
                self.assertEqual(r_ok["status"], "accepted")
                self.assertEqual(r_ok["heldout_verdicts"], {"passed": True, "redacted": True})
                audit_log = Path(td) / "state" / "heldout_audit.jsonl"
                self.assertTrue(audit_log.is_file())
                self.assertIn("with_base", audit_log.read_text())
            finally:
                daemon.stop()


class V011HardeningTests(unittest.TestCase):
    def test_cli_timeout_and_env_default(self):
        from amberlib.cli import build_parser

        with mock.patch.dict(os.environ, {"AMBER_TIMEOUT": "2400"}, clear=False):
            c_env = DaemonClient("http://127.0.0.1:8765")
            self.assertEqual(c_env.timeout, 2400.0)
            p = build_parser()
            a_eval = p.parse_args(["eval", "--files", "k.py", "--name", "x", "--timeout", "3600"])
            self.assertEqual(a_eval.timeout, 3600.0)
            a_vb = p.parse_args(["verify-bench", "--cmd", "echo ok", "--timeout", "420"])
            self.assertEqual(a_vb.timeout, 420.0)

    def test_restore_sources_evicts_discarded_sys_modules(self):
        from amberlib.printed import PrintedPackage

        fake_torch = _make_fake_torch()
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(sys.modules, {"torch": fake_torch}):
            pkg_dir = Path(td) / "pkg"
            pkg_dir.mkdir()
            for k, v in _make_toy_package_files().items():
                (pkg_dir / k).write_text(v)
            pkg = PrintedPackage(pkg_dir)
            orig_mods = pkg.modules
            _, cand_mods, prev_src = pkg.stage_bundle({"kernels.py": "SLEEP_S = 0.001\nLOGIT_SHIFT = 0.0\n"})
            cand_names = [cand_mods.loader.__name__, cand_mods.kernels.__name__, cand_mods.model.__name__]
            for n in cand_names:
                self.assertIn(n, sys.modules)
            pkg.restore_sources(prev_src, orig_mods)
            for n in cand_names:
                self.assertNotIn(n, sys.modules)
            self.assertIn(orig_mods.kernels.__name__, sys.modules)

    def test_redacted_heldout_gate_categories_and_summary(self):
        from amberlib.cli import format_eval_summary
        from amberlib.daemon import _redacted_gate_categories

        cats = _redacted_gate_categories(
            {
                "passed": False,
                "failure_reasons": [
                    "cached_decode_domain_delta_nll(0.0267>0.02)",
                    "non_finite_doc_nll_prefill_secret_doc_12",
                    "prefill_decode_parity_agg(0.05>0.03)",
                ],
            }
        )
        self.assertEqual(cats, ["cached_decode_domain_delta_nll", "non_finite_doc_nll", "prefill_decode_parity_agg"])
        for c in cats:
            self.assertNotIn("0.0267", c)
            self.assertNotIn("secret_doc_12", c)
        summary = format_eval_summary(
            {
                "name": "cand_x",
                "status": "rejected_heldout",
                "heldout_verdicts": {
                    "passed": False,
                    "redacted": True,
                    "failed_gates": ["cached_decode_domain_delta_nll"],
                },
            }
        )
        self.assertIn("heldout_failed(cached_decode_domain_delta_nll)", summary)

    def test_engine_transient_drift_confirm_and_oom_recovery(self):
        from amberlib.engine import Engine

        fake_torch = _make_fake_torch()

        class _FakeW:
            name = "fake"
            drift_limit_pct = 8.0
            min_gain_pct = 0.5
            guard_splits = ()

            def __init__(self):
                self.calls = 0
                self.oom_mode = False

            def keys(self):
                return [(16, 1)]

            def regimes(self):
                return {"uniform": {(16, 1): 1.0}}

            def setup(self):
                pass

            def forward(self, k, split):
                return [_FakeTensor([[1.0, 2.0]])]

            def quality(self, k, split, out):
                return None

            def error_scale(self, k, split):
                return None

            def timed(self, k):
                return lambda: None

            def recapture(self):
                pass

            def close(self):
                pass

        with mock.patch.dict(sys.modules, {"torch": fake_torch}), mock.patch("amberlib.engine.time.sleep"):
            w = _FakeW()
            eng = Engine(w)
            seq = [
                [{"key": "16x1", "median_ms": 10.0, "cv_pct": 0.1, "iters": 5}],  # prepare
                [{"key": "16x1", "median_ms": 12.0, "cv_pct": 0.1, "iters": 5}],  # transient +20% spike
                [{"key": "16x1", "median_ms": 10.0, "cv_pct": 0.1, "iters": 5}],  # confirm recovers -> OK!
                [{"key": "16x1", "median_ms": 10.0, "cv_pct": 0.1, "iters": 5}],  # candidate timing (no gain)
            ]

            def fake_measure(*_a, **_kw):
                if w.oom_mode:
                    raise RuntimeError("CUDA out of memory. Tried to allocate 256 MiB")
                return seq.pop(0)

            eng.measure = fake_measure  # type: ignore[method-assign]
            eng.prepare()
            # Transient spike on first re-time confirms clean on retry -> does NOT mark worker_degraded!
            r1 = eng.evaluate("noop", None, commit=False)
            self.assertEqual(r1["status"], "rejected_no_gain")
            self.assertIsNone(eng.degraded)

            # Persistent CUDA OOM on incumbent re-time returns worker_degraded cleanly instead of raising!
            w.oom_mode = True
            r2 = eng.evaluate("oom_cand", None, commit=False)
            self.assertEqual(r2["status"], "worker_degraded")
            self.assertIn("out of memory", (r2.get("worker_degraded") or "").lower())

    def test_chat_template_and_eos_finish_reason_in_serving(self):
        from amberlib.printed import PrintedEngineWorkload

        class _FakeTok:
            chat_template = "mock-template"
            eos_token_id = 42

            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
                return f"<|im_start|>{messages[-1]['content']}<|im_end|><|im_start|>assistant\n"

            def encode(self, text):
                return [1, 2, 3] if "<|im_start|>" in text else [9, 9]

            def decode(self, ids, skip_special_tokens=True):
                return f"decoded:{ids}"

        fake_torch = _make_fake_torch()
        files = _make_toy_package_files()
        # Replace generate() so chat-template prompt (starts with token 1) hits EOS=42 while raw prompt hits max_tokens
        files["model.py"] = files["model.py"].replace(
            "        out = [42] * min(max_tokens, 4)\n"
            "        return {'token_ids': out, 'text': f'ok layout={self.weights[\"layout\"]}', 'prompt_tokens': len(prompt_ids), 'output_tokens': len(out), 'ttft_ms': 12.5, 'tpot_ms': 3.2}",
            "        return ([11, 42] if (prompt_ids and prompt_ids[0] == 1) else [11, 22, 33])[:max_tokens]",
        )
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.dict(sys.modules, {"torch": fake_torch}),
            mock.patch("amberlib.engine.DRIFT_LIMIT_PCT", 25.0),
        ):
            daemon = AmberDaemon(
                host="127.0.0.1",
                control_port=0,
                serve_port=0,
                state_dir=Path(td) / "state",
            )
            daemon.start_background()
            try:
                ctrl = DaemonClient(f"http://127.0.0.1:{daemon.control_port}")
                ctrl.deploy(files=files)
                assert isinstance(daemon.state.workload, PrintedEngineWorkload)
                daemon.state.workload._tokenizer = _FakeTok()

                def post_serve(path: str, payload: dict):
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{daemon.serve_port}{path}",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                # Chat completions uses apply_chat_template -> prompt starts with 1 -> hits EOS 42 -> finish_reason="stop"
                chat_res = post_serve(
                    "/v1/chat/completions",
                    {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5},
                )
                self.assertEqual(chat_res["choices"][0]["finish_reason"], "stop")
                self.assertIn("42", chat_res["choices"][0]["message"]["content"])

                # Raw completions doesn't hit EOS -> finish_reason="length"
                cmpl_res = post_serve("/v1/completions", {"prompt": "raw", "max_tokens": 3})
                self.assertEqual(cmpl_res["choices"][0]["finish_reason"], "length")

                # Runner strips EOS and returns fewer tokens than max_tokens -> finish_reason="stop"
                early_res = post_serve("/v1/completions", {"prompt": "raw", "max_tokens": 10})
                self.assertEqual(early_res["choices"][0]["finish_reason"], "stop")
            finally:
                daemon.stop()

    def test_chat_template_discovered_from_nested_compat_dir(self):
        from amberlib.printed import PrintedEngineWorkload

        class _NoTemplateTok:
            chat_template = None
            eos_token_id = 42

            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
                assert self.chat_template and "compat-template" in self.chat_template
                return f"<compat>{messages[-1]['content']}</compat>"

            def encode(self, text):
                return [7, 8] if "<compat>" in text else [9, 9]

            def decode(self, ids, skip_special_tokens=True):
                return f"decoded:{ids}"

        fake_torch = _make_fake_torch()
        files = _make_toy_package_files()
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.dict(sys.modules, {"torch": fake_torch}),
            mock.patch("amberlib.engine.DRIFT_LIMIT_PCT", 25.0),
        ):
            ckpt_dir = Path(td) / "ckpt"
            (ckpt_dir / "tokenizer-compat").mkdir(parents=True)
            (ckpt_dir / "tokenizer-compat" / "chat_template.jinja").write_text(
                "{{ 'compat-template' }}", encoding="utf-8"
            )
            manifest = json.loads(files["manifest.json"])
            manifest["checkpoint"] = str(ckpt_dir)
            files["manifest.json"] = json.dumps(manifest)

            daemon = AmberDaemon(
                host="127.0.0.1",
                control_port=0,
                serve_port=0,
                state_dir=Path(td) / "state",
            )
            daemon.start_background()
            try:
                ctrl = DaemonClient(f"http://127.0.0.1:{daemon.control_port}")
                ctrl.deploy(files=files)
                assert isinstance(daemon.state.workload, PrintedEngineWorkload)
                daemon.state.workload._tokenizer = _NoTemplateTok()
                rendered = daemon.state.workload.format_chat([{"role": "user", "content": "hello"}])
                self.assertEqual(rendered, "<compat>hello</compat>")
            finally:
                daemon.stop()

    def test_zero_state_inplace_generic_attrs_and_hook(self):
        from amberlib.corpus_nll import _zero_state_inplace

        class _FakeTensor:
            def __init__(self, is_float: bool):
                self._is_float = is_float
                self.zeroed = False

            def is_floating_point(self):
                return self._is_float

            def is_complex(self):
                return False

            def zero_(self):
                self.zeroed = True

        fake_torch = types.SimpleNamespace(Tensor=_FakeTensor)

        class _CustomState:
            def __init__(self):
                self.k_cache = [_FakeTensor(True), None]
                self.v_cache = {"layer0": _FakeTensor(True)}
                self.ssm_state = _FakeTensor(True)
                self.pos_gpu = _FakeTensor(False)  # int tensor must NOT be zeroed!
                self.seq_len = 128

        class _HookState:
            def __init__(self):
                self.called = False

            def zero_inplace(self):
                self.called = True

        st = _CustomState()
        hk = _HookState()
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            _zero_state_inplace([st, hk])
        assert st.k_cache[0] is not None
        self.assertTrue(st.k_cache[0].zeroed)
        self.assertTrue(st.v_cache["layer0"].zeroed)
        self.assertTrue(st.ssm_state.zeroed)
        self.assertFalse(st.pos_gpu.zeroed)
        self.assertEqual(st.seq_len, 128)
        self.assertTrue(hk.called)

    def test_profile_does_not_attach_cupti(self):
        from amberlib.engine import Engine

        class _BoomProfiler:
            def profile(self, *args, **kwargs):
                raise AssertionError("torch.profiler.profile (CUPTI) must not be attached in-process")

        fake_torch: Any = _make_fake_torch()
        fake_torch.profiler = _BoomProfiler()

        class _TinyWorkload:
            def keys(self):
                return [(256, 1)]

            def timed(self, key):
                class _TimedFn:
                    def __call__(self):
                        pass

                    def reset(self, _n: int = 0):
                        pass

                return _TimedFn()

        with tempfile.TemporaryDirectory() as td, mock.patch.dict(sys.modules, {"torch": fake_torch}):
            eng = Engine(_TinyWorkload(), scratch=td)
            rows = eng.profile((256, 1), top=5)
            self.assertTrue(len(rows) >= 1)
            self.assertIn("us", rows[0])

    def test_tier_b_loader_releases_old_weights_and_recovers_after_oom(self):
        from amberlib.printed import PrintedEngineWorkload

        events: list[str] = []
        fake_torch = _make_fake_torch()
        files = _make_toy_package_files()
        files["loader.py"] = """
def load_weights(*, checkpoint, cache_dir, device="cuda", manifest=None):
    return {"layout": "base", "bias": 0.0, "tag": "ok"}
"""
        files["model.py"] = files["model.py"].replace(
            "    def rebind(self, kernels, manifest):",
            "    def close(self):\n        self.closed = True\n\n    def rebind(self, kernels, manifest):",
        )

        with tempfile.TemporaryDirectory() as td, mock.patch.dict(sys.modules, {"torch": fake_torch}):
            pkg_dir = Path(td) / "pkg"
            pkg_dir.mkdir()
            for k, v in files.items():
                (pkg_dir / k).write_text(v, encoding="utf-8")
            w = PrintedEngineWorkload(pkg_dir, repack_cache_dir=Path(td) / "cache")
            w.setup()
            orig_runner = w.runner
            self.assertIsNotNone(orig_runner)
            orig_runner.close = lambda: setattr(orig_runner, "closed", True)

            # Structural loader that fails with OOM after holding a local object
            oom_loader = """
def load_weights(*, checkpoint, cache_dir, device="cuda", manifest=None):
    partial = [0] * 1024
    raise RuntimeError("CUDA out of memory while loading new weights")
"""
            orig_release = w._release_active_weights

            def _tracked_release():
                events.append("release")
                orig_release()

            w._release_active_weights = _tracked_release  # type: ignore[method-assign]
            with self.assertRaises(RuntimeError):
                w.apply_bundle({"loader.py": oom_loader})

            # Must have released before loading AND recovered incumbent runner cleanly (never left runner=None!)
            self.assertGreaterEqual(events.count("release"), 2)
            self.assertTrue(getattr(orig_runner, "closed", False))
            self.assertIsNotNone(w.runner)
            self.assertEqual(w.weights["tag"], "ok")

            # Explicit unmounted guard raises clear RuntimeError, never No module named 'resin'
            w.runner = None
            w.engine = None
            with self.assertRaises(RuntimeError) as ctx:
                w.timed((256, 1))
            self.assertIn("not mounted", str(ctx.exception))

    def test_emitted_run_py_does_not_shadow_external_kernels_package(self):
        from amberlib.printed import PrintedPackage

        with tempfile.TemporaryDirectory() as td:
            pkg_dir = Path(td) / "pkg"
            emit_dir = Path(td) / "emitted"
            ext_dir = Path(td) / "site_ext"
            pkg_dir.mkdir()
            ext_dir.mkdir()
            pure_files = {
                "manifest.json": json.dumps({"name": "pure_emit_test", "schema_version": 2}),
                "loader.py": "def load_weights(*, checkpoint, cache_dir, device='cpu', manifest=None): return {}\n",
                "kernels.py": "LOCAL_KERNELS = True\n",
                "model.py": "def build_runner(*, weights, kernels, manifest): return object()\n",
            }
            for k, v in pure_files.items():
                (pkg_dir / k).write_text(v, encoding="utf-8")
            # Simulate HuggingFace's PyPI `kernels` package on sys.path
            (ext_dir / "kernels.py").write_text("PYPI_KERNELS_SENTINEL = 'from_pypi'\n", encoding="utf-8")

            pkg = PrintedPackage(pkg_dir)
            pkg.emit(emit_dir)

            # Execute emitted run.py import prelude with ext_dir on sys.path
            import subprocess

            code = (
                f"import sys, importlib.util; sys.path.insert(0, {str(ext_dir)!r}); "
                f"spec = importlib.util.spec_from_file_location('emitted_run', {str(emit_dir / 'run.py')!r}); "
                "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
                "assert getattr(mod.kernels, 'LOCAL_KERNELS', False) is True; "
                "import kernels; assert getattr(kernels, 'PYPI_KERNELS_SENTINEL', None) == 'from_pypi'; "
                "print('NO_SHADOW_OK')"
            )
            proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
            self.assertIn("NO_SHADOW_OK", proc.stdout)

    def test_v020_serve_first_sse_streaming_prefix_cache_cors_and_reasoning(self):
        from concurrent.futures import ThreadPoolExecutor

        from amberlib.cli import build_daemon_parser, build_parser

        # Verify CLI parsers for new v0.2.0 commands
        p = build_parser()
        a_run = p.parse_args(["run", "google/gemma-4-E4B-it", "--quant", "w4a16", "--port", "8080", "--max-batch", "8"])
        self.assertEqual(a_run.cmd, "run")
        self.assertEqual(a_run.quant, "w4a16")
        self.assertEqual(a_run.port, 8080)
        self.assertEqual(a_run.max_batch, 8)
        a_init = p.parse_args(["init", "org/model", "-o", "/tmp/pkg", "--build-corpus"])
        self.assertEqual(a_init.cmd, "init")
        self.assertTrue(a_init.build_corpus)
        a_chat = p.parse_args(["chat", "--prompt", "hi", "--temperature", "0.5", "--no-stream"])
        self.assertEqual(a_chat.cmd, "chat")
        self.assertTrue(a_chat.no_stream)
        self.assertEqual(p.parse_args(["prepare"]).cmd, "prepare")
        ad = build_daemon_parser().parse_args(["--serve-first", "--max-batch", "6", "--prefix-cache-size", "8"])
        self.assertTrue(ad.serve_first)
        self.assertEqual(ad.max_batch, 6)
        self.assertEqual(ad.prefix_cache_size, 8)

        # Build a tiny streaming-capable PrintedPackage (exposes new_state() + forward())
        stream_files = {
            "manifest.json": json.dumps(
                {
                    "name": "stream_toy",
                    "schema_version": 2,
                    "keys": [[16, 1]],
                    "regimes": {"uniform": {"16x1": 1.0}},
                    "verify_steps": 2,
                    "timed_tokens": 2,
                    "max_batch_size": 4,
                    "architecture": {"vocab_size": 16, "eos_token_id": 15},
                }
            ),
            "loader.py": "def load_weights(*, checkpoint, cache_dir, device='cpu', manifest=None): return {'ok': True}\n",
            "kernels.py": "STEP_OFFSET = 1\n",
            "model.py": """
import time

class _State:
    def __init__(self):
        self.tokens = []
        self.prefill_lens = []

class _Runner:
    def __init__(self, weights, kernels, manifest):
        self.weights = weights
        self.kernels = kernels
        self.manifest = manifest
        self.device = "cpu"
        self.max_batch_seen = 0

    def rebind(self, *, kernels, manifest):
        self.kernels = kernels
        self.manifest = manifest

    def new_state(self):
        return _State()

    def forward(self, ids, states, logits_for="last"):
        # ids may be list[list[int]] or torch.Tensor
        rows = ids.tolist() if hasattr(ids, "tolist") else ids
        bsz = len(rows)
        if bsz > self.max_batch_seen:
            self.max_batch_seen = bsz
        # Tiny deterministic logits [B, 16]: cycle tokens 2 -> 3 -> 4 -> 5 -> 15 (EOS)
        out = []
        for i, row in enumerate(rows):
            states[i].tokens.extend(row)
            n = len(states[i].tokens)
            # Small sleep during decode so concurrent HTTP threads overlap into a real batch
            if len(row) == 1:
                time.sleep(0.01)
            nxt = 15 if n >= 12 else ((n % 4) + 2)
            vec = [-5.0] * 16
            vec[nxt] = 10.0
            out.append(vec)
        return out

    def teacher_forced(self, prompts, steps, ref):
        import torch
        b = len(prompts)
        args = [[0 for _ in range(b)] for _ in range(steps)]
        vals = [[[10.0, 8.0, 6.0, 4.0, 2.0] for _ in range(b)] for _ in range(steps)]
        ids = [[[0, 1, 2, 3, 4] for _ in range(b)] for _ in range(steps)]
        return [torch.FakeTensor(args, is_float=False), torch.FakeTensor(vals, is_float=True), torch.FakeTensor(ids, is_float=False)]

    def make_timed(self, prompts, decode_steps):
        def fn():
            time.sleep(0.001)
        fn.reset = lambda _n=0: None
        return fn

def build_runner(*, weights, kernels, manifest):
    return _Runner(weights, kernels, manifest)

def rebind_runner(runner, *, weights, kernels, manifest):
    runner.rebind(kernels=kernels, manifest=manifest)
""",
        }

        class _MapTok:
            chat_template = "mock"
            eos_token_id = 15

            def __init__(self):
                self._vocab = {2: "A", 3: "B", 4: "END", 5: "Z", 15: ""}

            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, tools=None):
                prefix = "TOOLS|" if tools else ""
                return prefix + "|".join(f"{m['role']}:{m['content']}" for m in messages) + "|assistant:"

            def encode(self, text):
                return [(ord(c) % 10) + 1 for c in text][:8] or [1]

            def decode(self, ids, skip_special_tokens=True):
                return "".join(self._vocab.get(int(i), "?") for i in ids)

        fake_torch = _make_fake_torch()
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.dict(sys.modules, {"torch": fake_torch}),
            mock.patch("amberlib.engine.DRIFT_LIMIT_PCT", 25.0),
        ):
            daemon = AmberDaemon(
                host="127.0.0.1",
                control_port=0,
                serve_port=0,
                state_dir=Path(td) / "state",
                max_batch_size=4,
                prefix_cache_size=4,
            )
            daemon.start_background()
            try:
                ctrl = DaemonClient(f"http://127.0.0.1:{daemon.control_port}")
                dep = ctrl.deploy(files=stream_files, prepare_baseline=False)
                self.assertFalse(dep["baseline_prepared"])
                self.assertIsNone(dep["baseline"])
                assert daemon.state.workload is not None
                daemon.state.workload._tokenizer = _MapTok()

                serve_base = f"http://127.0.0.1:{daemon.serve_port}"

                # 1. CORS OPTIONS preflight
                opt_req = urllib.request.Request(f"{serve_base}/v1/chat/completions", method="OPTIONS")
                with urllib.request.urlopen(opt_req, timeout=10) as resp:
                    self.assertEqual(resp.status, 204)
                    self.assertEqual(resp.headers.get("Access-Control-Allow-Origin"), "*")

                # 2. SSE streaming with include_usage=True and stop sequence "END"
                sse_payload = {
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 10,
                    "temperature": 0.0,
                    "stop": ["END"],
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
                req = urllib.request.Request(
                    f"{serve_base}/v1/chat/completions",
                    data=json.dumps(sse_payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                events = []
                saw_done = False
                with urllib.request.urlopen(req, timeout=15) as resp:
                    self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
                    for raw in resp:
                        line = raw.decode("utf-8").strip()
                        if not line.startswith("data:"):
                            continue
                        val = line[5:].strip()
                        if val == "[DONE]":
                            saw_done = True
                            break
                        events.append(json.loads(val))
                self.assertTrue(saw_done)
                streamed_text = "".join(
                    (ev["choices"][0]["delta"].get("content") or "") for ev in events if ev.get("choices")
                )
                self.assertNotIn("END", streamed_text)
                self.assertTrue(any(ev.get("usage") for ev in events))
                fin = [
                    ev["choices"][0]["finish_reason"]
                    for ev in events
                    if ev.get("choices") and ev["choices"][0]["finish_reason"]
                ]
                self.assertEqual(fin[-1], "stop")

                # 3. Multi-turn prefix cache hit via /v1/completions (turn 2 extends turn 1 prompt)
                def post_json(path: str, payload: dict):
                    r = urllib.request.Request(
                        f"{serve_base}{path}",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(r, timeout=15) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                r1 = post_json("/v1/completions", {"prompt": [1, 2, 3], "max_tokens": 2, "temperature": 0.0})
                self.assertEqual(r1["amber_metrics"]["cached_tokens"], 0)
                r2 = post_json(
                    "/v1/completions",
                    {"prompt": [1, 2, 3, 5, 6, 7], "max_tokens": 2, "temperature": 0.0},
                )
                self.assertGreater(r2["amber_metrics"]["cached_tokens"], 0)

                # 4. Concurrent HTTP requests execute concurrently through ContinuousBatchScheduler
                with ThreadPoolExecutor(max_workers=3) as pool:
                    futs = [
                        pool.submit(
                            post_json,
                            "/v1/completions",
                            {"prompt": [1, 2, 3 + i], "max_tokens": 3, "temperature": 0.0},
                        )
                        for i in range(3)
                    ]
                    outs = [f.result() for f in futs]
                self.assertEqual(len(outs), 3)
                for o in outs:
                    self.assertGreaterEqual(o["usage"]["completion_tokens"], 1)

                # 5. On-demand `prepare()` transitions serve-first daemon to baseline_prepared=True
                prep = ctrl.prepare()
                self.assertTrue(prep["baseline_prepared"])
                self.assertFalse(prep["already_prepared"])
                self.assertTrue(ctrl.status()["baseline_prepared"])
            finally:
                daemon.stop()


if __name__ == "__main__":
    unittest.main()
