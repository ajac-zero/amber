"""Amber's generic persistent engine.

Loads a workload ONCE, freezes baseline reference outputs, then for each candidate patch:
hot-reload -> recapture graphs -> verify (strict + tolerant both reported) -> continuous-window timing ->
held-out re-verify before commit -> rollback if anything fails. Nothing here knows about any model family.
"""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import statistics
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .cost import TrafficRegime, key_str
from .printed import decode_bundle_patch
from .verifiers import BitExactVerifier, CorpusNLLVerifier, ToleranceVerifier, Verdict
from .workload import Assumptions

SPLITS = ("search", "heldout")
DRIFT_LIMIT_PCT = 8.0  # fresh incumbent slowdown beyond this (on CUDA) signals a degraded worker
CPU_DRIFT_LIMIT_PCT = 200.0  # non-CUDA CPU runs have no CUDA context degradation; absorb shared-CPU OS jitter


@dataclass
class EvalResult:
    name: str
    status: str = "rejected_error"
    # accepted (verified and committed) | verified_not_committed (--no-commit) | rejected_no_gain (verified, but gain
    # below the commit threshold) | rejected_numerics | rejected_guard (fails on inputs that violate an assumption)
    # | rejected_heldout | rejected_error
    verify_mode: str = "tolerant"
    reload_tier: str = "fast"
    committed: bool = False
    hot_reload_seconds: float = 0.0
    verify_seconds: float = 0.0
    measure_seconds: float = 0.0
    total_seconds: float = 0.0
    verdicts: dict[str, Any] = field(default_factory=dict)
    heldout_verdicts: dict[str, Any] | None = None
    timings: list[dict[str, Any]] = field(default_factory=list)
    score_ms: float | None = None
    regime_ms: dict[str, float] = field(default_factory=dict)
    gain_vs_incumbent_pct: float | None = None
    gain_vs_baseline_pct: float | None = None
    error: str | None = None
    replaced: str | None = None
    budget: dict[str, Any] | None = None  # tolerant-limit use: incumbent vs this candidate's stack
    profile_diff: list[dict[str, Any]] | None = None  # per-kernel before/after (eval --profile)
    incumbent_before_ms: float | None = None  # commit-time incumbent score before this eval
    incumbent_fresh_ms: float | None = (
        None  # the incumbent re-timed at the start of THIS eval (gain is measured against it)
    )
    incumbent_drift_pct: float | None = None  # fresh vs commit-time incumbent timing
    worker_degraded: str | None = None  # set when the worker must be recycled (stack is replayed from the board)


def _release_gpu_memory() -> None:
    """Reclaim Python references and cached CUDA allocator blocks on tight-VRAM cards."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass


def _is_cuda_oom(exc: BaseException) -> bool:
    name = type(exc).__name__
    msg = str(exc).lower()
    return "outofmemory" in name.lower() or "out of memory" in msg or "cuda error: out of memory" in msg


class Engine:
    def __init__(
        self, workload, *, strict=None, tolerant=None, scratch: str = "/tmp/amber_candidates", regime: str | None = None
    ):
        self.w = workload
        self.strict = strict or BitExactVerifier()
        # a workload may supply its own tolerant verifier (e.g. teacher-forced logit regret for LLM decode)
        self.tolerant = tolerant or getattr(workload, "tolerant_verifier", None) or ToleranceVerifier()
        self.scratch = Path(scratch)
        self.regime = regime
        self.ref: dict[tuple, list] = {}
        self.ref_quality: dict[tuple, float | None] = {}
        self.corpus_ref: dict[str, dict[str, Any]] = {}
        self.baseline_timings: list[dict[str, Any]] = []
        self.incumbent_ms: float | None = None
        self.baseline_ms: float | None = None
        self.stack: list[dict[str, Any]] = []  # committed patches in order: name, source, mode, restore
        self.regimes: dict[str, TrafficRegime] = {}
        self.inc_ref: dict | None = None  # outputs of the committed stack (None = baseline) for bit-exact-vs-incumbent
        self.inc_budget: dict = {}
        self.degraded: str | None = None

    @property
    def committed_names(self) -> list[str]:
        return [e["name"] for e in self.stack]

    def splits(self) -> tuple[str, ...]:
        """search + heldout + any guard splits (inputs that violate a patch's assumptions; the output must stay exact)."""
        return SPLITS + tuple(getattr(self.w, "guard_splits", ()))

    def guard_splits(self) -> tuple[str, ...]:
        return tuple(getattr(self.w, "guard_splits", ()))

    def snapshot(self) -> list[dict[str, Any]]:
        return [{k: e[k] for k in ("name", "source", "mode", "reload_tier") if k in e} for e in self.stack]

    def _ctx(self):
        return SimpleNamespace(
            model=self.w.model,
            workload=self.w,
            runner=getattr(self.w, "runner", None),
            package=getattr(self.w, "package", None),
            assume=getattr(self.w, "assume", None) or Assumptions(),
        )

    # ---------------------------------------------------------------- prepare
    def prepare(self) -> dict[str, Any]:
        import torch

        w = self.w
        w.setup()
        self.regimes = {n: TrafficRegime(n, wts) for n, wts in w.regimes().items()}
        ext_fn = getattr(w, "external_reference", None)
        uses_corpus = bool(getattr(w, "uses_corpus_nll", False))
        if uses_corpus:
            assert isinstance(self.tolerant, CorpusNLLVerifier)
            for split in self.splits():
                if split in getattr(w, "_corpus_splits", {}):
                    rep = w.corpus_score(split)
                    # Baseline must itself pass finiteness, parity, and state sensitivity (fail-closed!)
                    bv = self.tolerant.check_report(rep, rep)
                    if not bv.passed:
                        raise RuntimeError(f"Baseline failed corpus NLL sanity on {split}: {bv.metrics}")
                    self.corpus_ref[split] = rep
        for key in w.keys():
            for split in self.splits():
                a = w.forward(key, split)
                b = w.forward(key, split)
                exact_rep = all(torch.equal(x, y) for x, y in zip(a, b, strict=False))
                if not exact_rep and not uses_corpus:
                    rep_v = self.tolerant.check(a, b)
                    if not rep_v.passed:
                        raise RuntimeError(f"Baseline is not repeat-stable on {key_str(key)}/{split}: {rep_v.metrics}")
                ext = ext_fn(key, split) if callable(ext_fn) else None
                ref = ext if ext is not None else a
                self.ref[(key, split)] = ref
                self.ref_quality[(key, split)] = w.quality(key, split, ref)
        self.baseline_timings = self.measure()
        self.baseline_ms = self.incumbent_ms = self._score(self.baseline_timings)
        return {
            "workload": w.name,
            "keys": [key_str(k) for k in w.keys()],
            "guard_splits": list(self.guard_splits()),
            "baseline_timings": self.baseline_timings,
            "baseline_ms": self.baseline_ms,
            "regime_ms": self._regime_ms(self.baseline_timings),
            "baseline_quality": {key_str(k): self.ref_quality[(k, "heldout")] for k in w.keys()},
            "baseline_corpus_nll": {
                sp: {
                    "corpus_sha256": r["corpus_sha256"],
                    "prefill_nll": r["prefill"]["aggregate_nll"],
                    "decode_nll": r["cached_decode"]["aggregate_nll"],
                    "parity_agg": r["prefill_decode_parity"]["aggregate_abs_diff"],
                }
                for sp, r in self.corpus_ref.items()
            }
            if uses_corpus
            else None,
        }

    def close(self) -> None:
        self.w.close()

    # ---------------------------------------------------------------- timing
    def measure(self, target_window_s: float = 0.15, repeats: int | None = None) -> list[dict[str, Any]]:
        """Continuous-window timing: n back-to-back calls between two syncs, repeated; median + CV over windows.

        A workload's timed() callable may expose reset(steps): called before each window so every window starts from
        the same state (e.g. decode batches whose KV length would otherwise grow from window to window).
        """
        import torch

        repeats = repeats or getattr(self.w, "timing_repeats", 3)
        use_cuda = bool(torch.cuda.is_available())
        out = []
        for key in self.w.keys():
            fn = self.w.timed(key)
            reset = getattr(fn, "reset", None)
            if reset:
                reset(6)
            for _ in range(3):
                fn()
            if use_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            if use_cuda:
                torch.cuda.synchronize()
            probe = max(time.perf_counter() - t0, 1e-5)
            n = max(5, min(200, int(target_window_s / probe)))
            samples = []
            for _ in range(repeats):
                if reset:
                    reset(n)
                if use_cuda:
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(n):  # continuous window: no per-step host sync
                    fn()
                if use_cuda:
                    torch.cuda.synchronize()
                samples.append((time.perf_counter() - t0) * 1000.0 / n)
            med = statistics.median(samples)
            cv = statistics.stdev(samples) / statistics.mean(samples) * 100.0 if len(samples) > 1 else 0.0
            out.append({"key": key_str(key), "median_ms": round(med, 4), "cv_pct": round(cv, 3), "iters_per_window": n})
        return out

    def _score(self, timings) -> float:
        if self.regime:
            if self.regime not in self.regimes:
                raise ValueError(f"unknown regime {self.regime!r}; available: {list(self.regimes)}")
            return round(self.regimes[self.regime].expected_ms(timings), 4)
        return round(statistics.mean(t["median_ms"] for t in timings), 4)

    def _regime_ms(self, timings) -> dict[str, float]:
        return {n: r.expected_ms(timings) for n, r in self.regimes.items()}

    def set_target(self, weights: dict[str, float], *, name: str = "active_target") -> dict[str, Any]:
        """Dynamically switch the active optimization target distribution (from live telemetry or explicit batch job)."""
        parsed = {
            tuple(int(x) for x in k.split("x")) if isinstance(k, str) else tuple(k): float(v)
            for k, v in weights.items()
            if float(v) > 0.0
        }
        if not parsed:
            raise ValueError("target weights must contain at least one positive weight")
        valid_keys = set(self.w.keys())
        unknown = [key_str(k) for k in parsed if k not in valid_keys]
        if unknown:
            # Project unknown shapes onto the nearest deployed shape key so explicit batch jobs always work!
            remapped: dict[tuple, float] = {}
            for k, v in parsed.items():
                if k in valid_keys:
                    remapped[k] = remapped.get(k, 0.0) + v
                else:
                    nearest = min(
                        valid_keys,
                        key=lambda vk: abs(vk[1] - k[1]) * 10.0 + abs(vk[0] - k[0]) / max(vk[0], k[0], 1),
                    )
                    remapped[nearest] = remapped.get(nearest, 0.0) + v
            parsed = remapped
        total = sum(parsed.values())
        normed = {k: v / total for k, v in parsed.items()}
        self.regimes[name] = TrafficRegime(name, normed)
        self.regime = name
        # Re-score baseline and incumbent under the new target distribution
        if self.baseline_timings:
            self.baseline_ms = self._score(self.baseline_timings)
        self.incumbent_ms = self._score(self.measure())
        return {
            "target_name": name,
            "weights": {key_str(k): round(v, 4) for k, v in normed.items()},
            "baseline_ms": self.baseline_ms,
            "incumbent_ms": self.incumbent_ms,
        }

    def active_target_weights(self) -> dict[str, float]:
        if self.regime and self.regime in self.regimes:
            return {key_str(k): round(v, 4) for k, v in self.regimes[self.regime].weights.items()}
        ks = self.w.keys()
        u = 1.0 / max(1, len(ks))
        return {key_str(k): round(u, 4) for k in ks}

    # ---------------------------------------------------------------- verification
    @staticmethod
    def _agg(dst: dict[str, Any], metrics: dict[str, Any]) -> None:
        """Aggregate per-key metrics: bools AND together, mean/min metrics track worst-case, counts sum cleanly."""
        for k, v in metrics.items():
            if isinstance(v, bool):
                dst[k] = dst.get(k, True) and v
            elif isinstance(v, (int, float)):
                if k == "top1_agree":
                    dst[k] = min(dst.get(k, v), v)
                elif k in ("token_mismatches", "decisions"):
                    dst[k] = dst.get(k, 0) + v
                else:
                    dst[k] = max(dst.get(k, v), v)

    def _collect(self, splits) -> dict:
        return {(k, sp): [t.clone() for t in self.w.forward(k, sp)] for k in self.w.keys() for sp in splits}

    def _verify(self, splits) -> tuple[Verdict, Verdict, Verdict]:
        """(strict vs baseline, tolerant vs baseline, bit-exact vs incumbent)."""
        import torch

        splits = (splits,) if isinstance(splits, str) else tuple(splits)
        strict_ok, tol_ok, inc_ok, repeat_ok, tol_repeat_ok, alias_ok = True, True, True, True, True, True
        sm: dict[str, Any] = {}
        tm: dict[str, Any] = {}
        im: dict[str, Any] = {}
        per_key_tol: dict[str, Any] = {}
        uses_corpus = bool(getattr(self.w, "uses_corpus_nll", False))
        for key, split in [(k, sp) for k in self.w.keys() for sp in splits]:
            a = self.w.forward(key, split)
            b = self.w.forward(key, split)
            key_rep_ok = all(torch.equal(x, y) for x, y in zip(a, b, strict=False))
            key_tol_rep_ok = True
            if not key_rep_ok:
                repeat_ok = False
                if not uses_corpus and not self.tolerant.check(a, b).passed:
                    tol_repeat_ok = False
                    key_tol_rep_ok = False
            if any(x.numel() > 0 and x.data_ptr() == y.data_ptr() for x, y in zip(a, b, strict=False)):
                alias_ok = False
            ref = self.ref[(key, split)]
            vs = self.strict.check(ref, a)
            strict_ok &= vs.passed
            self._agg(sm, vs.metrics)
            if not uses_corpus:
                cq = self.w.quality(key, split, a)
                scale = self.w.error_scale(key, split)
                vt = self.tolerant.check(
                    ref, a, scale=scale, ref_quality=self.ref_quality[(key, split)], cand_quality=cq
                )
                tol_ok &= vt.passed
                self._agg(tm, vt.metrics)
                tm["limits"] = vt.metrics.get("limits")
                per_key_tol[f"{key_str(key)}/{split}"] = {
                    "passed": bool(vt.passed and key_tol_rep_ok),
                    **{mk: mv for mk, mv in vt.metrics.items() if mk != "limits"},
                }
            inc = self.inc_ref.get((key, split)) if self.inc_ref else None
            vi = self.strict.check(inc if inc is not None else ref, a)
            inc_ok &= vi.passed
            self._agg(im, vi.metrics)
        if uses_corpus:
            assert isinstance(self.tolerant, CorpusNLLVerifier)
            per_split_corpus: dict[str, Any] = {}
            all_failures: list[str] = []
            for split in splits:
                if split not in self.corpus_ref:
                    tol_ok = False
                    r = f"missing_frozen_corpus_ref_{split}"
                    per_split_corpus[split] = {"passed": False, "reason": r}
                    all_failures.append(r)
                    continue
                cand_rep = self.w.corpus_score(split)
                vt = self.tolerant.check_report(self.corpus_ref[split], cand_rep)
                tol_ok &= vt.passed
                self._agg(tm, vt.metrics)
                tm["limits"] = vt.metrics.get("limits")
                per_split_corpus[split] = {
                    "passed": vt.passed,
                    **{mk: mv for mk, mv in vt.metrics.items() if mk != "limits"},
                }
                sp_reasons = list(vt.metrics.get("failure_reasons") or [])
                if not sp_reasons and vt.metrics.get("reason"):
                    sp_reasons = [str(vt.metrics["reason"])]
                prefix = f"{split}:" if len(splits) > 1 else ""
                all_failures.extend(f"{prefix}{r}" for r in sp_reasons)
            tm["per_split"] = per_split_corpus
            if all_failures:
                tm["failure_reasons"] = all_failures
        else:
            tm["per_key"] = per_key_tol
        for m in (sm, tm, im):
            m["repeat_deterministic"] = repeat_ok
            m["repeat_stable"] = tol_repeat_ok
            m["no_output_aliasing"] = alias_ok
        if not tol_repeat_ok:
            tm.setdefault("failure_reasons", []).append("repeat_unstable")
        if not alias_ok:
            tm.setdefault("failure_reasons", []).append("output_aliasing")
        return (
            Verdict(strict_ok and repeat_ok and alias_ok, sm),
            Verdict(tol_ok and tol_repeat_ok and alias_ok, tm),
            Verdict(inc_ok and repeat_ok and alias_ok, im),
        )

    def _gate(self, mode: str, vs: Verdict, vt: Verdict, vi: Verdict) -> bool:
        if mode == "strict":
            return vs.passed
        if mode == "incremental":
            return vt.passed and vi.passed
        return vt.passed

    def _budget(self, vt: Verdict) -> dict:
        fn = getattr(self.tolerant, "budget", None)
        return fn(vt.metrics) if fn else {}

    def _set_incumbent(self, vt: Verdict | None) -> None:
        """Record the committed stack's outputs and tolerance use, for bit-exactness and budget reporting."""
        self.inc_ref = self._collect(self.splits()) if self.stack else None
        self.inc_budget = self._budget(vt) if (vt is not None and self.stack) else {}

    @staticmethod
    def _vd(strict: Verdict, tol: Verdict, inc: Verdict | None = None) -> dict[str, Any]:
        out = {"strict": {"passed": strict.passed, **strict.metrics}, "tolerant": {"passed": tol.passed, **tol.metrics}}
        if inc is not None:
            out["incremental"] = {"passed": inc.passed, **inc.metrics}  # bit-exact vs the current incumbent
        return out

    # ---------------------------------------------------------------- candidates
    def _load(self, name: str, source: str):
        self.scratch.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha1(source.encode()).hexdigest()[:8]
        path = self.scratch / f"cand_{name}_{h}_{int(time.time() * 1000)}.py"
        path.write_text(source)  # file-backed so @triton.jit can read its own source
        spec = importlib.util.spec_from_file_location(path.stem, str(path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load candidate module spec from {path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not hasattr(mod, "apply"):
            raise ValueError("candidate must define apply(ctx) -> restore_fn")
        return mod

    # ---------------------------------------------------------------- committed stack
    def _apply(self, name: str, source: str):
        """Apply either a PrintedPackage file bundle or a classic `apply(ctx) -> restore_fn` patch.

        Returns `(restore_fn, reload_tier)` where `reload_tier` is `"fast"` or `"structural"`.
        """
        bundle = decode_bundle_patch(source)
        if bundle is not None:
            apply_bundle = getattr(self.w, "apply_bundle", None)
            if not callable(apply_bundle):
                raise TypeError(f"workload {self.w.name!r} does not support printed-package bundle patches")
            return apply_bundle(bundle)
        mod = self._load(name, source)
        tier = "structural" if bool(getattr(mod, "STRUCTURAL", False)) else "fast"
        return mod.apply(self._ctx()), tier

    def emit(self, out_dir: str | Path) -> dict[str, Any]:
        """Materialize the current winning printed engine package to `out_dir`."""
        fn = getattr(self.w, "emit", None)
        if not callable(fn):
            raise TypeError(f"workload {self.w.name!r} does not support emit()")
        return fn(out_dir, committed_stack=self.snapshot())

    def _unwind(self, recapture: bool = True) -> None:
        for e in reversed(self.stack):
            try:
                e["restore"]()
            except Exception:
                traceback.print_exc()
        self.stack.clear()
        gc.collect()
        if recapture:
            self.w.recapture()

    def rebuild(self, entries: list[dict[str, Any]], retime: bool = True) -> dict[str, Any]:
        """Replace the committed stack with `entries` (name, source, mode), re-verified from the original baseline.

        Used to boot a worker from the board's saved stack, to revert one patch, and to evaluate a replacement.
        retime=False leaves incumbent_ms alone (used when restoring a stack whose score is already known, so a
        rejected --replaces does not re-time the incumbent and drift it).
        """
        self._unwind(recapture=False)
        self.inc_ref, self.inc_budget = None, {}
        vt = None
        try:
            for e in entries:
                restore, tier = self._apply(e["name"], e["source"])
                self.stack.append({**e, "reload_tier": tier, "restore": restore})
            self.w.recapture()
            if entries:
                vs, vt, _ = self._verify(self.splits())
                strict_stack = all(e["mode"] == "strict" for e in entries)
                if not (vs if strict_stack else vt).passed:
                    raise RuntimeError("rebuilt stack failed verification: " + str(self._vd(vs, vt)))
        except Exception:
            self._unwind()
            self.inc_ref, self.inc_budget = None, {}
            self.incumbent_ms = self.baseline_ms
            raise
        self._set_incumbent(vt)
        if retime:
            self.incumbent_ms = self._score(self.measure()) if entries else self.baseline_ms
        return {
            "committed": self.committed_names,
            "incumbent_ms": self.incumbent_ms,
            "tolerance_budget": self.inc_budget,
        }

    def revert(self, name: str) -> dict[str, Any]:
        """Remove one committed patch; the rest are re-applied in order and re-verified."""
        if name not in self.committed_names:
            raise ValueError(f"{name!r} is not committed; committed: {self.committed_names}")
        return self.rebuild([e for e in self.snapshot() if e["name"] != name])

    # ---------------------------------------------------------------- candidates
    def evaluate(
        self,
        name: str,
        source: str | None,
        *,
        mode: str = "tolerant",
        commit: bool = True,
        min_gain_pct: float | None = None,
        replaces: str | None = None,
        profile_key: tuple | None = None,
    ) -> dict[str, Any]:
        """Evaluate one candidate on top of the committed stack.

        mode: strict (bit-exact vs the original baseline) | tolerant | incremental (tolerant vs the baseline and
        bit-exact vs the incumbent). All verdicts are reported either way.
        replaces: the name of a committed patch this candidate supersedes. The stack is rebuilt without it, the
        candidate goes on top, and it must beat the OLD incumbent by the commit threshold; otherwise the old stack
        is restored without re-timing (the incumbent score does not drift).
        profile_key: also return a per-kernel before/after profile diff for that shape key.
        """
        if mode not in ("strict", "tolerant", "incremental"):
            raise ValueError("mode must be 'strict', 'tolerant' or 'incremental'")
        if min_gain_pct is None:  # commit threshold should sit above the workload's measured noise floor
            min_gain_pct = getattr(self.w, "min_gain_pct", 0.25)
        t_start = time.monotonic()
        res = EvalResult(name=name, verify_mode=mode, replaced=replaces, incumbent_before_ms=self.incumbent_ms)
        restore = None
        committed = False
        prior = self.snapshot()
        # Re-time the incumbent now: warm-state drift (a fraction of a percent) is absorbed, and a degraded worker
        # (e.g. after a failed graph capture) is detected instead of silently benchmarking on it.
        if self.incumbent_ms is None:
            raise RuntimeError("Engine.prepare() must be called before evaluate()")
        _release_gpu_memory()
        try:
            fresh = self._score(self.measure())
        except Exception as exc:
            if not _is_cuda_oom(exc):
                raise
            # On tight-VRAM GPUs, reclaim cached blocks once and retry before declaring the worker degraded.
            _release_gpu_memory()
            try:
                fresh = self._score(self.measure())
            except Exception as retry_exc:
                self.degraded = f"incumbent re-time failed ({type(retry_exc).__name__}): {retry_exc}"
                res.status = "worker_degraded"
                res.worker_degraded = self.degraded
                res.total_seconds = round(time.monotonic() - t_start, 3)
                return asdict(res)
        res.incumbent_fresh_ms = fresh
        drift_pct = round((fresh - self.incumbent_ms) / self.incumbent_ms * 100.0, 2)
        res.incumbent_drift_pct = drift_pct
        if drift_pct > self._drift_limit_pct():
            # Confirm once after a brief settle + memory cleanup so a transient host-CPU spike doesn't force a full restart.
            _release_gpu_memory()
            time.sleep(0.5)
            confirm = self._score(self.measure())
            confirm_drift = round((confirm - self.incumbent_ms) / self.incumbent_ms * 100.0, 2)
            res.incumbent_fresh_ms = confirm
            res.incumbent_drift_pct = confirm_drift
            fresh = confirm
            drift_pct = confirm_drift
            if drift_pct > self._drift_limit_pct():
                self.degraded = f"incumbent re-timed {res.incumbent_drift_pct:+.1f}% slower vs its commit-time score"
                res.status = "worker_degraded"
                res.worker_degraded = self.degraded
                res.total_seconds = round(time.monotonic() - t_start, 3)
                return asdict(res)
        base_ms = fresh
        try:
            if replaces:
                if replaces not in self.committed_names:
                    raise ValueError(f"replaces={replaces!r} is not committed; committed: {self.committed_names}")
                self.rebuild([e for e in prior if e["name"] != replaces], retime=False)
            prof_before = self._profile_map(profile_key) if (profile_key and source) else None
            t0 = time.monotonic()
            reload_tier = "fast"
            if source:
                restore, reload_tier = self._apply(name, source)
                self.w.recapture()
            res.reload_tier = reload_tier
            res.hot_reload_seconds = round(time.monotonic() - t0, 3)

            t1 = time.monotonic()
            vs, vt, vi = self._verify(("search",))
            res.verdicts = self._vd(vs, vt, vi)
            res.budget = {"incumbent": self.inc_budget, "candidate": self._budget(vt)}
            gate_ok = self._gate(mode, vs, vt, vi)
            guard_ok = True
            if gate_ok and self.guard_splits():
                gs, gt, gi = self._verify(self.guard_splits())
                res.verdicts["guard"] = self._vd(gs, gt, gi)
                guard_ok = self._gate(mode, gs, gt, gi)
            res.verify_seconds = round(time.monotonic() - t1, 3)
            if not gate_ok:
                res.status = "rejected_numerics"
            elif not guard_ok:
                # exact on the benchmark inputs but wrong on inputs that violate an assumption: the patch must check
                # ctx.assume.<name> (and fall back to the original code) before using a shortcut.
                res.status = "rejected_guard"
            else:
                t2 = time.monotonic()
                _release_gpu_memory()
                res.timings = self.measure()
                res.score_ms = self._score(res.timings)
                res.regime_ms = self._regime_ms(res.timings)
                res.gain_vs_incumbent_pct = round((base_ms - res.score_ms) / base_ms * 100.0, 3)
                if self.baseline_ms:
                    res.gain_vs_baseline_pct = round((self.baseline_ms - res.score_ms) / self.baseline_ms * 100.0, 3)
                res.measure_seconds = round(time.monotonic() - t2, 3)
                if prof_before is not None and profile_key is not None:
                    res.profile_diff = self._profile_diff(prof_before, self._profile_map(profile_key))
                if restore is None or res.gain_vs_incumbent_pct <= min_gain_pct:
                    res.status = "rejected_no_gain"
                else:
                    hs, ht, hi = self._verify(("heldout",))  # disjoint inputs the search never touched
                    res.heldout_verdicts = self._vd(hs, ht, hi)
                    if not self._gate(mode, hs, ht, hi):
                        res.status = "rejected_heldout"
                    elif not commit:
                        res.status = "verified_not_committed"
                    else:
                        self.stack.append(
                            {
                                "name": name,
                                "source": source,
                                "mode": mode,
                                "reload_tier": reload_tier,
                                "restore": restore,
                            }
                        )
                        self.incumbent_ms = res.score_ms
                        committed = True
                        res.status = "accepted"
                        self._set_incumbent(vt)
        except Exception as exc:
            res.status = "rejected_error"
            res.error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-900:]}"
        finally:
            if restore is not None and not committed:
                try:
                    restore()
                finally:
                    _release_gpu_memory()
                    self.w.recapture()
            if replaces and not committed:
                try:
                    self.rebuild(prior, retime=False)  # put the superseded stack back; its score is already known
                except Exception as exc:
                    res.error = (res.error or "") + f"\nrestore of previous stack failed: {exc}"
            if replaces and committed:
                self._set_incumbent(vt)
            if res.status == "rejected_error":
                self._health_after_error(res)
            res.committed = committed
            res.total_seconds = round(time.monotonic() - t_start, 3)
        return asdict(res)

    def _drift_limit_pct(self) -> float:
        custom = getattr(self.w, "drift_limit_pct", None)
        if custom is not None:
            return float(custom)
        try:
            import torch

            if not torch.cuda.is_available():
                return CPU_DRIFT_LIMIT_PCT
        except Exception:
            return CPU_DRIFT_LIMIT_PCT
        return DRIFT_LIMIT_PCT

    def _health_after_error(self, res: EvalResult) -> None:
        """A failed candidate (e.g. a graph-capture error) can leave the runtime degraded; check right away."""
        try:
            if self.incumbent_ms is None:
                return
            fresh = self._score(self.measure())
            drift = (fresh - self.incumbent_ms) / self.incumbent_ms * 100.0
            if drift > self._drift_limit_pct():
                self.degraded = (
                    f"after a failed candidate the incumbent re-timed {drift:+.1f}% slower vs its commit-time score"
                )
        except Exception as exc:
            self.degraded = f"health check failed after a candidate error: {type(exc).__name__}: {exc}"
        res.worker_degraded = self.degraded

    def _profile_map(self, key: tuple) -> dict[str, list]:
        """Measure per-op CUDA time using TorchDispatchMode + CUDA Events (never attaches CUPTI in-process)."""
        import collections

        import torch

        fn = self.w.timed(key)
        reset = getattr(fn, "reset", None)
        if reset:
            reset(6)
        for _ in range(3):
            fn()
        use_cuda = bool(getattr(torch, "cuda", None) and torch.cuda.is_available())
        if use_cuda:
            torch.cuda.synchronize()

        agg: dict[str, list[float | int]] = collections.defaultdict(lambda: [0.0, 0])
        dispatch_mod = None
        try:
            from torch.utils._python_dispatch import TorchDispatchMode

            dispatch_mod = TorchDispatchMode
        except Exception:
            dispatch_mod = None

        if use_cuda and dispatch_mod is not None:
            records: list[tuple[str, Any, Any]] = []

            class _CudaEventDispatchMode(dispatch_mod):  # type: ignore[misc,valid-type]
                def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                    s = torch.cuda.Event(enable_timing=True)
                    e = torch.cuda.Event(enable_timing=True)
                    s.record()
                    out = func(*args, **(kwargs or {}))
                    e.record()
                    records.append((str(func)[:200], s, e))
                    return out

            step_s = torch.cuda.Event(enable_timing=True)
            step_e = torch.cuda.Event(enable_timing=True)
            step_s.record()
            with _CudaEventDispatchMode():
                fn()
            step_e.record()
            torch.cuda.synchronize()

            total_step_us = float(step_s.elapsed_time(step_e)) * 1000.0
            accounted_us = 0.0
            for name, s, e in records:
                us = float(s.elapsed_time(e)) * 1000.0
                agg[name][0] = float(agg[name][0]) + us
                agg[name][1] = int(agg[name][1]) + 1
                accounted_us += us
            unaccounted = total_step_us - accounted_us
            if unaccounted > max(50.0, 0.05 * total_step_us):
                agg["custom_or_triton_or_graph_kernels"][0] = unaccounted
                agg["custom_or_triton_or_graph_kernels"][1] = 1
            return dict(agg)

        # Fallback (CPU or mock torch without TorchDispatchMode): time total step without attaching CUPTI
        t0 = time.perf_counter()
        fn()
        if use_cuda:
            torch.cuda.synchronize()
        agg["step_total"][0] = (time.perf_counter() - t0) * 1e6
        agg["step_total"][1] = 1
        return dict(agg)

    @staticmethod
    def _profile_diff(before: dict, after: dict, top: int = 12) -> list[dict[str, Any]]:
        rows = []
        for name in set(before) | set(after):
            b, a = before.get(name, [0.0, 0]), after.get(name, [0.0, 0])
            rows.append(
                {
                    "name": name,
                    "before_us": round(b[0], 1),
                    "after_us": round(a[0], 1),
                    "delta_us": round(a[0] - b[0], 1),
                    "calls_before": int(b[1]),
                    "calls_after": int(a[1]),
                }
            )
        rows.sort(key=lambda r: abs(r["delta_us"]), reverse=True)
        return rows[:top]

    def profile(self, key: tuple | None = None, top: int = 10) -> list[dict[str, Any]]:
        key = key or self.w.keys()[-1]
        rows = sorted(self._profile_map(key).items(), key=lambda kv: kv[1][0], reverse=True)[:top]
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        return [{"name": k, "us": round(v[0], 1), "calls": int(v[1])} for k, v in rows]
