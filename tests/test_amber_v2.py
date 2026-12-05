"""Unit & live two-plane HTTP integration tests for model-agnostic Amber (`amberd` + `amber`).

Runs cleanly on CPU without GPU or torch by injecting a minimal tensor shim into sys.modules["torch"],
exercising the exact production DistributionVerifier, TelemetryCollector, PrintedPackage, Engine,
AmberDaemon (Control Plane + Serving Plane HTTP servers), DaemonClient, and CLI code paths.
"""

from __future__ import annotations

import json
import math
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


if __name__ == "__main__":
    unittest.main()
