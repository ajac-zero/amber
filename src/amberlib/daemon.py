"""Amber two-plane model-agnostic GPU daemon (`amberd`).

Plane 1 — Serving Plane (default :8000, OpenAI-compatible):
    GET  /health
    GET  /v1/models
    POST /v1/completions
    POST /v1/chat/completions
    Serves the currently active deployed PrintedPackage and records every request into TelemetryCollector.

Plane 2 — Agent Control Plane (default :8765, JSON RPC):
    GET  /health, /info, /status, /telemetry, /board
    POST /deploy, /target, /profile, /eval, /revert, /reset-board, /promote, /rollback, /verify-bench, /emit, /shutdown

Amber itself contains zero hardcoded model architectures or kernels. Agents deploy any model package via
`amber deploy <dir>`, monitor live traffic drift via `amber telemetry`, retarget via `amber target`, optimize via
`amber eval`, and promote/rollback live serving atomically.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import __version__
from .engine import Engine
from .printed import REQUIRED_FILES, PrintedEngineWorkload
from .serving import ContinuousBatchScheduler, PrefixCache, SamplingParams, TokenDelta
from .telemetry import TelemetryCollector
from .worker import JsonBoard


def _split_reasoning(text: str) -> tuple[str | None, str]:
    """Split complete `<think>...</think>` or `<|thought|>...<|thought|>` blocks into (reasoning, content)."""
    stripped = text.lstrip()
    for open_tag, close_tag in (("<think>", "</think>"), ("<|thought|>", "<|thought|>")):
        if stripped.startswith(open_tag):
            rest = stripped[len(open_tag) :]
            end = rest.find(close_tag)
            if end != -1:
                reasoning = rest[:end].strip()
                content = rest[end + len(close_tag) :].lstrip("\n")
                return reasoning, content
    return None, text


def _redacted_gate_categories(hv_gate: dict[str, Any]) -> list[str]:
    """Extract only high-level failing gate class names (zero doc IDs, domain names, or numeric values)."""
    raw = hv_gate.get("failure_reasons") or ([hv_gate["reason"]] if hv_gate.get("reason") else [])
    cats: list[str] = []
    for item in raw:
        s = str(item).split("(", 1)[0].strip()
        for prefix in ("doc_shape_mismatch", "non_finite_doc_nll"):
            if s.startswith(prefix):
                s = prefix
                break
        if s and s not in cats:
            cats.append(s)
    return cats


def _env_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "gpu": None,
        "vram_total_gib": None,
        "vram_free_gib": None,
        "torch": None,
        "cuda": None,
        "triton": None,
        "resin": None,
    }
    for name in ("torch", "triton", "resin"):
        try:
            m = __import__(name)
            info[name] = getattr(m, "__version__", "installed")
        except Exception:
            pass
    try:
        import torch

        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cuda"] = torch.version.cuda
            free_b, total_b = torch.cuda.mem_get_info(0)
            info["vram_total_gib"] = round(total_b / (1024**3), 2)
            info["vram_free_gib"] = round(free_b / (1024**3), 2)
    except Exception:
        pass
    return info


class AmberDaemonState:
    """Thread-safe state shared between the Control Plane (:8765) and Serving Plane (:8000)."""

    def __init__(
        self,
        *,
        state_dir: str | Path | None = None,
        serve_url: str = "http://127.0.0.1:8000",
        drift_threshold: float = 0.20,
        min_samples_for_drift: int = 5,
        require_base_hash: bool = True,
        redact_heldout: bool = True,
        max_batch_size: int | None = None,
        prefix_cache_size: int = 4,
    ):
        self.state_dir = Path(state_dir or (Path.home() / ".amber" / "state")).expanduser().resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        (self.state_dir / "deployments").mkdir(parents=True, exist_ok=True)
        self.serve_url = serve_url
        self.require_base_hash = bool(require_base_hash)
        self.redact_heldout = bool(redact_heldout)
        self.max_batch_size_override = int(max_batch_size) if max_batch_size is not None else None
        self.prefix_cache = PrefixCache(max_entries=max(0, int(prefix_cache_size)))
        self.scheduler: ContinuousBatchScheduler | None = None
        self.lock = threading.RLock()
        self.telemetry = TelemetryCollector(
            drift_threshold=drift_threshold,
            min_samples_for_drift=min_samples_for_drift,
        )
        self.board = JsonBoard(self.state_dir / "board.json")
        self.workload: PrintedEngineWorkload | None = None
        self.eng: Engine | None = None
        self.prep: dict[str, Any] | None = None
        self.baseline_prepared: bool = False
        self.original_deployment: dict[str, Any] | None = (
            None  # immutable S0 baseline; never overwritten by promote/restart/rollback!
        )
        self.active_deployment: dict[str, Any] | None = None
        self.promoted_history: list[dict[str, Any]] = []
        self.promoted_stack: list[dict[str, Any]] = []
        self.staging_stack: list[dict[str, Any]] = []
        self._gpu_mode: str = "promoted"  # "promoted" (live :8000) | "staging" (agent eval/profile/pull)
        self._reloading: bool = False
        self._inflight = 0
        self._inflight_lock = threading.Lock()
        self._bench_history: list[dict[str, Any]] = []

    def _stop_scheduler(self) -> None:
        if self.scheduler is not None:
            try:
                self.scheduler.close()
            except Exception:
                pass
            self.scheduler = None
        self.prefix_cache.clear()

    def _start_scheduler(self, w: PrintedEngineWorkload) -> None:
        self._stop_scheduler()
        if not w.supports_streaming_scheduler():
            return
        max_bs = self.max_batch_size_override or int(w.manifest.get("max_batch_size", 4) or 4)

        def _runner_provider():
            self._ensure_mode("promoted")
            return self.workload.runner if self.workload is not None else None

        self.scheduler = ContinuousBatchScheduler(
            runner_provider=_runner_provider,
            decode_fn=w.decode,
            max_batch_size=max(1, max_bs),
            prefix_cache=self.prefix_cache,
            lock=self.lock,
        )

    def ensure_prepared(self) -> dict[str, Any]:
        """Run S0 baseline timing and corpus-NLL baseline once when booted in serve-first mode."""
        with self.lock:
            eng, _ = self._require_deployed()
            if self.baseline_prepared and self.prep is not None:
                return {"baseline_prepared": True, "already_prepared": True, "baseline": self.prep}
            if self.scheduler is not None:
                self.scheduler.pause()
            self.prefix_cache.clear()
            self._reloading = True
            try:
                prep = eng.prepare()
                self.prep = prep
                self.baseline_prepared = True
                init_target = eng.active_target_weights()
                if self.active_deployment is not None:
                    self.active_deployment["target_weights"] = init_target
                if self.original_deployment is not None:
                    self.original_deployment["target_weights"] = init_target
                (self.state_dir / "frozen_baseline.json").write_text(
                    json.dumps({"original_deployment": self.original_deployment, "baseline": prep}, indent=2) + "\n"
                )
                return {"baseline_prepared": True, "already_prepared": False, "baseline": prep}
            finally:
                self._reloading = False
                if self.scheduler is not None:
                    self.scheduler.resume()

    def _require_deployed(self) -> tuple[Engine, PrintedEngineWorkload]:
        if self.eng is None or self.workload is None:
            raise RuntimeError("no model deployed yet; run `amber deploy <package_dir>` first")
        return self.eng, self.workload

    def _ensure_mode(self, mode: str) -> None:
        """Lazily switch the single GPU runner between live `promoted_stack` and agent `staging_stack`.

        Zero-cost no-op when already in `mode` or when promoted and staging stacks are identical.
        Uses `retime=False` so switching modes never introduces timing drift into `incumbent_ms`.
        """
        eng, _ = self._require_deployed()
        if self._gpu_mode == mode:
            return
        target = self.promoted_stack if mode == "promoted" else self.staging_stack
        if eng.snapshot() != target:
            eng.rebuild(target, retime=False)
        self._gpu_mode = mode

    # ------------------------------------------------------------------ info & status
    def info(self) -> dict[str, Any]:
        with self.lock:
            tel = self.telemetry.snapshot()
            return {
                "amber_version": __version__,
                "serve_url": self.serve_url,
                "environment": _env_info(),
                "deployed": self.active_deployment,
                "baseline_prepared": self.baseline_prepared,
                "promoted_revisions": len(self.promoted_history),
                "incumbent_ms": self.eng.incumbent_ms if self.eng else None,
                "committed_patches": list(self.eng.committed_names) if self.eng else [],
                "prefix_cache": self.prefix_cache.stats(),
                "streaming_scheduler": self.scheduler is not None,
                "telemetry_summary": {
                    "recent_requests": tel["recent_requests"],
                    "drift_score": tel["drift_score"],
                    "needs_optimization": tel["needs_optimization"],
                    "live_distribution": tel["live_distribution"],
                    "optimized_target": tel["optimized_target"],
                },
            }

    def status(self) -> dict[str, Any]:
        if self._reloading:
            return {"deployed": self.active_deployment, "state": "reloading", "environment": _env_info()}
        with self.lock:
            if self.eng is None or self.workload is None:
                return {"deployed": None, "state": "idle_no_deployment", "environment": _env_info()}
            if self.baseline_prepared:
                self._ensure_mode("staging")
            return {
                "state": "ready",
                "deployed": self.active_deployment,
                "baseline_prepared": self.baseline_prepared,
                "original_baseline_revision": self.original_deployment["revision"]
                if self.original_deployment
                else None,
                "source_hash": self.source_hash(),
                "target_name": self.eng.regime or "uniform",
                "active_target_weights": self.eng.active_target_weights(),
                "baseline": self.prep,
                "incumbent_ms": self.eng.incumbent_ms,
                "committed": [e["name"] for e in self.staging_stack],
                "promoted_patches": [e["name"] for e in self.promoted_stack],
                "unpromoted_staging_changes": self.staging_stack != self.promoted_stack,
                "tolerance_budget": self.eng.inc_budget,
                "prefix_cache": self.prefix_cache.stats(),
                "streaming_scheduler": self.scheduler is not None,
                "board_entries": len(self.board.get("entries", [])),
                "notes_count": len(self.board.get("notes", [])),
                "promoted_revisions": [h["revision"] for h in self.promoted_history],
                "benchmarks": self._bench_history[-5:],
            }

    def board_entries(self, limit: int = 20) -> list[dict[str, Any]]:
        entries = list(self.board.get("entries", []))
        return entries[-limit:] if limit > 0 else entries

    def source_hash(self) -> str | None:
        """Short deterministic hash of the active package's files (including manifest.json) for concurrency safety."""
        if self.workload is None:
            return None
        import hashlib

        payload = {
            **self.workload.package.file_hashes(),
            "manifest.json": hashlib.sha256(
                json.dumps(self.workload.package.manifest, sort_keys=True).encode("utf-8")
            ).hexdigest(),
        }
        h = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        return h[:12]

    def get_source(self) -> dict[str, Any]:
        with self.lock:
            eng, w = self._require_deployed()
            self._ensure_mode("staging")
            return {
                "name": w.name,
                "revision": self.active_deployment["revision"] if self.active_deployment else None,
                "source_hash": self.source_hash(),
                "incumbent_ms": eng.incumbent_ms,
                "committed": list(eng.committed_names),
                "files": {
                    "manifest.json": json.dumps(w.package.manifest, indent=2) + "\n",
                    **w.package.sources,
                },
            }

    def post_note(
        self,
        *,
        body: str,
        agent: str = "byoa",
        kind: str = "note",
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        """Post a message to the shared multi-agent collaboration board (claims, findings, dead ends, handoffs)."""
        if kind not in ("note", "claim", "finding", "handoff"):
            raise ValueError("kind must be one of: note, claim, finding, handoff")
        if not body or not body.strip():
            raise ValueError("note body must be non-empty")
        with self.lock:
            notes = list(self.board.get("notes", []))
            item = {
                "id": (notes[-1]["id"] + 1) if notes else 1,
                "ts": int(time.time()),
                "agent": str(agent),
                "kind": kind,
                "tags": [str(t) for t in (tags or [])],
                "source_hash": self.source_hash(),
                "incumbent_ms": self.eng.incumbent_ms if self.eng else None,
                "body": body.strip()[:4000],
            }
            notes.append(item)
            self.board["notes"] = notes[-200:]
            return item

    def list_notes(self, *, limit: int = 30, kind: str | None = None) -> list[dict[str, Any]]:
        with self.lock:
            notes = list(self.board.get("notes", []))
            if kind:
                notes = [n for n in notes if n.get("kind") == kind]
            return notes[-limit:] if limit > 0 else notes

    # ------------------------------------------------------------------ deploy / promote / rollback
    def deploy(
        self,
        *,
        files: dict[str, str] | None = None,
        package_dir: str | None = None,
        regime: str | None = None,
        prepare_baseline: bool = True,
    ) -> dict[str, Any]:
        """Deploy an agent-printed model package onto this GPU daemon and activate serving."""
        with self.lock:
            t0 = time.monotonic()
            rev_id = f"rev_{int(time.time())}_{uuid.uuid4().hex[:6]}"
            deploy_dir = self.state_dir / "deployments" / rev_id
            deploy_dir.mkdir(parents=True, exist_ok=True)

            if files is not None:
                missing = [f for f in REQUIRED_FILES if f not in files]
                if missing:
                    raise ValueError(f"deploy bundle missing required files: {missing}")
                for fname, content in files.items():
                    if fname in REQUIRED_FILES:
                        (deploy_dir / fname).write_text(str(content))
            elif package_dir is not None:
                src_dir = Path(package_dir).expanduser().resolve()
                missing = [f for f in REQUIRED_FILES if not (src_dir / f).is_file()]
                if missing:
                    raise FileNotFoundError(f"package_dir {src_dir} missing required files: {missing}")
                for fname in REQUIRED_FILES:
                    text = (src_dir / fname).read_text()
                    if fname == "manifest.json":
                        m = json.loads(text)
                        cs = m.get("corpus_splits")
                        if isinstance(cs, dict):
                            m["corpus_splits"] = {
                                k: str((src_dir / v).resolve())
                                if (not Path(v).is_absolute() and (src_dir / v).is_file())
                                else v
                                for k, v in cs.items()
                            }
                            text = json.dumps(m, indent=2) + "\n"
                    (deploy_dir / fname).write_text(text)
            else:
                raise ValueError("deploy requires either `files` or `package_dir`")

            self._reloading = True
            self._stop_scheduler()
            try:
                if self.eng is not None:
                    try:
                        self.eng.close()
                    except Exception:
                        pass
                    self.eng = None
                    self.workload = None

                w = PrintedEngineWorkload(
                    package_dir=deploy_dir,
                    repack_cache_dir=self.state_dir
                    / "repack_cache"
                    / json.loads((deploy_dir / "manifest.json").read_text()).get("name", "model"),
                )
                eng = Engine(w, regime=regime)
                if prepare_baseline:
                    prep: dict[str, Any] | None = eng.prepare()
                    self.baseline_prepared = True
                else:
                    w.setup_serving()
                    prep = None
                    self.baseline_prepared = False
                self.workload = w
                self.eng = eng
                self.prep = prep

                init_target = eng.active_target_weights()
                self.telemetry.configure_keys(w.keys(), initial_target=init_target)
                meta = {
                    "revision": rev_id,
                    "name": w.name,
                    "checkpoint": w.manifest.get("checkpoint", w.name),
                    "deploy_dir": str(deploy_dir),
                    "deployed_at": int(time.time()),
                    "boot_seconds": round(time.monotonic() - t0, 2),
                    "file_hashes": w.package.file_hashes(),
                    "target_weights": init_target,
                    "committed_patches": [],
                    "stack": [],
                }
                self.active_deployment = {k: v for k, v in meta.items() if k != "stack"}
                self.original_deployment = dict(self.active_deployment)
                self.promoted_stack = []
                self.staging_stack = []
                self._gpu_mode = "promoted"
                self.promoted_history = [dict(meta)]
                self.board["stack"] = []
                if prep is not None:
                    (self.state_dir / "frozen_baseline.json").write_text(
                        json.dumps({"original_deployment": self.original_deployment, "baseline": prep}, indent=2) + "\n"
                    )
                self._start_scheduler(w)
                return {
                    "deployed": self.active_deployment,
                    "baseline": prep,
                    "baseline_prepared": self.baseline_prepared,
                    "active_target_weights": init_target,
                }
            finally:
                self._reloading = False

    def set_target(
        self,
        *,
        from_telemetry: bool = False,
        weights: dict[str, float] | None = None,
        regime: str | None = None,
        name: str | None = None,
    ) -> dict[str, Any]:
        """Update the optimization target from live telemetry, a named regime, or explicit batch weights."""
        with self.lock:
            self.ensure_prepared()
            eng, _ = self._require_deployed()
            if from_telemetry:
                snap = self.telemetry.snapshot()
                live = snap["live_distribution"]
                if not live:
                    raise ValueError("no live serving telemetry recorded yet; send traffic or specify --shapes")
                out = eng.set_target(live, name=name or f"live_{int(time.time())}")
                out["source"] = "telemetry"
                out["prior_drift_score"] = snap["drift_score"]
                return out
            if regime:
                if regime not in eng.regimes:
                    raise ValueError(f"unknown regime {regime!r}; available: {sorted(eng.regimes)}")
                wmap = {f"{k[0]}x{k[1]}": v for k, v in eng.regimes[regime].weights.items()}
                out = eng.set_target(wmap, name=regime)
                out["source"] = "regime"
                return out
            if weights:
                out = eng.set_target(weights, name=name or f"batch_{int(time.time())}")
                out["source"] = "explicit"
                return out
            raise ValueError("set_target requires one of: from_telemetry=True, regime, or weights")

    def promote(self) -> dict[str, Any]:
        """Atomically promote the verified winning staging stack into live :8000 serving & reset drift."""
        with self.lock:
            eng, w = self._require_deployed()
            self._ensure_mode("staging")
            self.prefix_cache.clear()
            rev_id = f"rev_{int(time.time())}_{uuid.uuid4().hex[:6]}"
            promo_dir = self.state_dir / "deployments" / rev_id
            emitted = eng.emit(promo_dir)
            target_weights = eng.active_target_weights()
            target_name = eng.regime or "uniform"
            self.telemetry.mark_promoted(target_weights, name=target_name)
            self.promoted_stack = list(self.staging_stack)
            self._gpu_mode = "promoted"
            meta = {
                "revision": rev_id,
                "name": w.name,
                "checkpoint": w.manifest.get("checkpoint", w.name),
                "deploy_dir": str(promo_dir),
                "promoted_at": int(time.time()),
                "file_hashes": emitted["file_hashes"],
                "target_name": target_name,
                "target_weights": target_weights,
                "incumbent_ms": eng.incumbent_ms,
                "committed_patches": [e["name"] for e in self.promoted_stack],
            }
            self.active_deployment = dict(meta)
            self.promoted_history.append({**meta, "stack": list(self.promoted_stack)})
            self._start_scheduler(w)
            return {
                "promoted": meta,
                "emitted": emitted,
                "telemetry_drift_reset": True,
            }

    def rollback(self) -> dict[str, Any]:
        """Atomically roll live :8000 serving back to the previous promoted revision while keeping S0 baseline immutable."""
        with self.lock:
            eng, w = self._require_deployed()
            if len(self.promoted_history) < 2:
                raise RuntimeError("no previous promoted revision to roll back to")
            self.prefix_cache.clear()
            self.promoted_history.pop()
            prev = self.promoted_history[-1]
            self.promoted_stack = list(prev.get("stack", []))
            self.staging_stack = list(self.promoted_stack)
            self.board["stack"] = list(self.staging_stack)
            eng.rebuild(self.promoted_stack, retime=True)
            self._gpu_mode = "promoted"
            if prev.get("target_weights"):
                eng.set_target(prev["target_weights"], name=prev.get("target_name", "rolled_back"))
                self.telemetry.mark_promoted(prev["target_weights"], name=prev.get("target_name", "rolled_back"))
            self.active_deployment = {k: v for k, v in prev.items() if k != "stack"}
            self._start_scheduler(w)
            return {"rolled_back_to": prev["revision"], "active": self.active_deployment}

    def restart(self) -> dict[str, Any]:
        """Cleanly reset the active GPU runtime from the IMMUTABLE original S0 baseline and replay committed stack.

        Crucially, `restart()` NEVER boots `Engine.prepare()` from an already-promoted patched directory—so
        `eng.ref`, `eng.corpus_ref`, and `eng.baseline_ms` remain permanently anchored to the original baseline.
        """
        with self.lock:
            if self.active_deployment is None:
                return {"restarted": True, "deployed": None}
            self._reloading = True
            self._stop_scheduler()
            try:
                base_dep = self.original_deployment or self.active_deployment
                base_dir = base_dep["deploy_dir"]
                saved_stack = list(self.staging_stack or self.board.get("stack", []))
                saved_target = self.eng.active_target_weights() if self.eng is not None else None
                saved_target_name = (self.eng.regime or "uniform") if self.eng is not None else "uniform"
                was_prepared = self.baseline_prepared
                if self.eng is not None:
                    try:
                        self.eng.close()
                    except Exception:
                        pass
                    self.eng = None
                    self.workload = None
                try:
                    import gc

                    import torch

                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                t0 = time.monotonic()
                w = PrintedEngineWorkload(
                    package_dir=base_dir,
                    repack_cache_dir=self.state_dir / "repack_cache" / base_dep.get("name", "model"),
                )
                eng = Engine(w)
                if was_prepared or saved_stack:
                    prep: dict[str, Any] | None = eng.prepare()
                    self.baseline_prepared = True
                else:
                    w.setup_serving()
                    prep = None
                    self.baseline_prepared = False
                if saved_stack:
                    try:
                        eng.rebuild(saved_stack)
                        self.staging_stack = eng.snapshot()
                        self.board["stack"] = list(self.staging_stack)
                    except Exception:
                        self.staging_stack = []
                        self.board["stack"] = []
                if saved_target and saved_target_name != "uniform" and self.baseline_prepared:
                    eng.set_target(saved_target, name=saved_target_name)
                self.workload = w
                self.eng = eng
                self.prep = prep
                self._gpu_mode = "staging" if self.staging_stack != self.promoted_stack else "promoted"
                self._start_scheduler(w)
                return {
                    "restarted": True,
                    "restart_seconds": round(time.monotonic() - t0, 2),
                    "baseline_revision": base_dep["revision"],
                    "revision": self.active_deployment["revision"],
                    "committed": [e["name"] for e in self.staging_stack],
                    "incumbent_ms": eng.incumbent_ms,
                }
            finally:
                self._reloading = False

    # ------------------------------------------------------------------ optimization RPCs
    def profile(self, key: str | None = None, top: int = 10) -> list[dict[str, Any]]:
        with self.lock:
            self.ensure_prepared()
            eng, _ = self._require_deployed()
            self._ensure_mode("staging")
            k = tuple(int(x) for x in key.split("x")) if key else None
            return eng.profile(k, top=top)

    def revert(self, name: str) -> dict[str, Any]:
        with self.lock:
            self.ensure_prepared()
            eng, _ = self._require_deployed()
            self._ensure_mode("staging")
            self.prefix_cache.clear()
            out = eng.revert(name)
            self.staging_stack = eng.snapshot()
            self.board["stack"] = list(self.staging_stack)
            return out

    def reset_board(self) -> dict[str, Any]:
        with self.lock:
            self.ensure_prepared()
            eng, _ = self._require_deployed()
            self._ensure_mode("staging")
            self.prefix_cache.clear()
            self.board["entries"] = []
            self.board["stack"] = []
            self.staging_stack = []
            eng.rebuild([])
            return {"cleared": True, "incumbent_ms": eng.incumbent_ms}

    def evaluate(
        self,
        name: str,
        source: str | None,
        *,
        mode: str = "tolerant",
        commit: bool = True,
        agent_id: str = "byoa",
        hypothesis: str = "",
        replaces: str | None = None,
        profile: str | None = None,
        base_hash: str | None = None,
    ) -> dict[str, Any]:
        with self.lock:
            self.ensure_prepared()
            eng, _ = self._require_deployed()
            self._ensure_mode("staging")
            self.prefix_cache.clear()
            cur_hash = self.source_hash()
            if (self.require_base_hash and not base_hash) or (base_hash and cur_hash and base_hash != cur_hash):
                return {
                    "name": name,
                    "status": "rejected_stale_base",
                    "committed": False,
                    "expected_base_hash": base_hash,
                    "current_source_hash": cur_hash,
                    "incumbent_ms": eng.incumbent_ms,
                    "committed_patches": list(eng.committed_names),
                    "note": "Missing or stale base_hash; run `amber pull` to rebase your edit onto the current winning source.",
                }
            start_ts = round(time.time(), 3)
            pk = None
            if profile:
                pk = eng.w.keys()[-1] if profile == "last" else tuple(int(x) for x in profile.split("x"))
            res = eng.evaluate(name, source, mode=mode, commit=commit, replaces=replaces, profile_key=pk)
            end_ts = round(time.time(), 3)
            res["agent_id"] = agent_id
            res["hypothesis"] = hypothesis
            res["incumbent_ms"] = eng.incumbent_ms
            res["baseline_ms"] = eng.baseline_ms
            res["source_hash"] = self.source_hash()
            res["committed_patches"] = list(eng.committed_names)
            if res.get("status") == "worker_degraded":
                deg = list(self.board.get("degraded_events", []))
                deg.append({"ts": int(end_ts), "name": name, "reason": res.get("worker_degraded")})
                self.board["degraded_events"] = deg[-50:]
                try:
                    rec = self.restart()
                    res["auto_recovered"] = True
                    res["recovery"] = rec
                except Exception as exc:
                    res["auto_recovered"] = False
                    res["recovery_error"] = f"{type(exc).__name__}: {exc}"
                return res
            self.staging_stack = eng.snapshot()
            self.board["stack"] = list(self.staging_stack)
            if self.redact_heldout and res.get("heldout_verdicts") is not None:
                # Preserve full heldout details in server-side audit log while preventing adaptive overfitting!
                with open(self.state_dir / "heldout_audit.jsonl", "a") as hf:
                    hf.write(
                        json.dumps(
                            {
                                "ts": int(end_ts),
                                "name": name,
                                "agent": agent_id,
                                "heldout_verdicts": res["heldout_verdicts"],
                            }
                        )
                        + "\n"
                    )
                hv = res["heldout_verdicts"]
                gate_key = mode if mode in hv else "tolerant"
                hv_gate = hv.get(gate_key) or {}
                passed = bool(hv_gate.get("passed", False))
                redacted_hv: dict[str, Any] = {"passed": passed, "redacted": True}
                if not passed:
                    failed_gates = _redacted_gate_categories(hv_gate)
                    if failed_gates:
                        redacted_hv["failed_gates"] = failed_gates
                res["heldout_verdicts"] = redacted_hv
            entries = list(self.board.get("entries", []))
            verdicts = res.get("verdicts") or {}
            tol_v = verdicts.get("tolerant") or {}
            strict_v = verdicts.get("strict") or {}
            inc_v = verdicts.get("incremental") or {}
            guard_v = ((verdicts.get("guard") or {}).get("strict" if mode == "strict" else "tolerant")) or {}
            failure_reasons: list[str] = []
            if mode == "strict" and strict_v and not strict_v.get("passed", True):
                failure_reasons.append(f"strict_mismatch(max_abs={strict_v.get('max_abs')})")
            elif mode == "incremental" and inc_v and not inc_v.get("passed", True):
                failure_reasons.append(f"incremental_mismatch(max_abs={inc_v.get('max_abs')})")
            if tol_v.get("failure_reasons"):
                failure_reasons.extend(str(r) for r in tol_v["failure_reasons"])
            elif tol_v.get("reason"):
                failure_reasons.append(str(tol_v["reason"]))
            elif tol_v and not tol_v.get("passed", True) and not failure_reasons:
                failure_reasons.append("tolerant_failed")
            if guard_v and not guard_v.get("passed", True):
                g_reasons = guard_v.get("failure_reasons") or (
                    [guard_v["reason"]] if guard_v.get("reason") else ["guard_failed"]
                )
                failure_reasons.extend(f"guard:{r}" for r in g_reasons)
            hv = res.get("heldout_verdicts")
            if res.get("status") == "rejected_heldout":
                if isinstance(hv, dict) and hv.get("redacted"):
                    fg = hv.get("failed_gates") or []
                    if fg:
                        failure_reasons.append(f"heldout_failed({','.join(str(x) for x in fg)})")
                    else:
                        failure_reasons.append("heldout_failed(redacted)")
                elif isinstance(hv, dict):
                    hv_gate = hv.get(mode if mode in hv else "tolerant") or {}
                    h_reasons = hv_gate.get("failure_reasons") or (
                        [hv_gate["reason"]] if hv_gate.get("reason") else ["heldout_failed"]
                    )
                    failure_reasons.extend(f"heldout:{r}" for r in h_reasons)
            timings_ms = {
                str(t["key"]): round(float(t["median_ms"]), 4)
                for t in (res.get("timings") or [])
                if isinstance(t, dict) and "key" in t and "median_ms" in t
            }
            entries.append(
                {
                    "id": len(entries) + 1,
                    "start_ts": start_ts,
                    "ts": int(end_ts),
                    "end_ts": end_ts,
                    "total_seconds": res["total_seconds"],
                    "hot_reload_seconds": res["hot_reload_seconds"],
                    "verify_seconds": res["verify_seconds"],
                    "measure_seconds": res["measure_seconds"],
                    "agent": agent_id,
                    "name": name,
                    "hypothesis": hypothesis,
                    "replaces": replaces,
                    "mode": mode,
                    "reload_tier": res.get("reload_tier", "fast"),
                    "target": eng.regime or "uniform",
                    "status": res["status"],
                    "gain_pct": res["gain_vs_incumbent_pct"],
                    "gain_vs_baseline_pct": res.get("gain_vs_baseline_pct"),
                    "score_ms": res["score_ms"],
                    "timings_ms": timings_ms or None,
                    "strict_pass": strict_v.get("passed"),
                    "tolerant_pass": tol_v.get("passed"),
                    "mean_kl_nats": tol_v.get("mean_kl_nats"),
                    "mean_delta_nll": tol_v.get("mean_delta_nll"),
                    "decode_delta_nll": tol_v.get("decode_delta_nll"),
                    "prefill_delta_nll": tol_v.get("prefill_delta_nll"),
                    "worst_domain_delta_nll": tol_v.get("worst_domain_delta_nll"),
                    "max_doc_delta_nll": tol_v.get("max_doc_delta_nll"),
                    "parity_agg_abs_diff": tol_v.get("parity_agg_abs_diff"),
                    "parity_agg_limit": tol_v.get("parity_agg_limit"),
                    "parity_max_doc_abs_diff": tol_v.get("parity_max_doc_abs_diff"),
                    "parity_max_doc_limit": tol_v.get("parity_max_doc_limit"),
                    "failure_reasons": failure_reasons,
                    "guard_pass": guard_v.get("passed") if guard_v else None,
                    "committed": res["committed"],
                    "error": (res["error"] or "")[:200] or None,
                }
            )
            self.board["entries"] = entries[-200:]
            return res

    def emit(self, out_dir: str) -> dict[str, Any]:
        with self.lock:
            eng, _ = self._require_deployed()
            self._ensure_mode("staging")
            return eng.emit(out_dir)

    def verify_bench(self, cmd: str, *, timeout_seconds: int = 600) -> dict[str, Any]:
        """Run a user/agent outer benchmark command against live Serving Plane (`AMBER_SERVE_URL`)."""
        t0 = time.monotonic()
        env = {**os.environ, "AMBER_SERVE_URL": self.serve_url}
        proc = subprocess.run(
            cmd,
            shell=True,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        rec = {
            "ts": int(time.time()),
            "cmd": cmd,
            "returncode": proc.returncode,
            "passed": proc.returncode == 0,
            "seconds": round(time.monotonic() - t0, 2),
            "stdout_tail": proc.stdout[-1500:],
            "stderr_tail": proc.stderr[-800:],
        }
        with self.lock:
            self._bench_history.append(rec)
        return rec

    # ------------------------------------------------------------------ Serving Plane execution
    def serve_stream(
        self,
        prompt: str | list[int],
        *,
        params: SamplingParams | None = None,
        max_tokens: int = 64,
        temperature: float = 0.0,
    ):
        """Stream `TokenDelta`s for a prompt via ContinuousBatchScheduler (or single-chunk fallback)."""
        with self._inflight_lock:
            self._inflight += 1
            conc = self._inflight
        try:
            with self.lock:
                _, w = self._require_deployed()
                self._ensure_mode("promoted")
                eos_ids = w._eos_token_ids()
                if params is None:
                    sp = SamplingParams(max_tokens=max_tokens, temperature=temperature, eos_ids=frozenset(eos_ids))
                elif not params.eos_ids and eos_ids:
                    sp = SamplingParams(
                        max_tokens=params.max_tokens,
                        temperature=params.temperature,
                        top_p=params.top_p,
                        top_k=params.top_k,
                        min_p=params.min_p,
                        repetition_penalty=params.repetition_penalty,
                        stop=params.stop,
                        seed=params.seed,
                        eos_ids=frozenset(eos_ids),
                    )
                else:
                    sp = params
                sched = self.scheduler
                prompt_ids = w.tokenize(prompt)

            if sched is not None:
                last_delta: TokenDelta | None = None
                gen = sched.submit(prompt_ids, sp)
                try:
                    for delta in gen:
                        last_delta = delta
                        yield delta
                finally:
                    gen.close()
                if last_delta is not None:
                    ttft = float(last_delta.ttft_ms or 0.0)
                    tpot = float(last_delta.tpot_ms if last_delta.tpot_ms is not None else ttft)
                    self.telemetry.record(
                        prompt_tokens=int(last_delta.prompt_tokens or len(prompt_ids)),
                        output_tokens=int(last_delta.output_tokens),
                        concurrency=conc,
                        ttft_ms=ttft,
                        tpot_ms=tpot,
                    )
                return

            # Fallback path for custom runners exposing only generate() (no new_state/forward)
            with self.lock:
                _, w = self._require_deployed()
                self._ensure_mode("promoted")
                out = w.serve_generate(prompt, max_tokens=sp.max_tokens, temperature=sp.temperature)
            self.telemetry.record(
                prompt_tokens=int(out["prompt_tokens"]),
                output_tokens=int(out["output_tokens"]),
                concurrency=conc,
                ttft_ms=float(out["ttft_ms"]),
                tpot_ms=float(out["tpot_ms"]),
            )
            yield TokenDelta(
                token_id=None,
                text=str(out["text"]),
                finish_reason=str(out.get("finish_reason", "length")),
                prompt_tokens=int(out["prompt_tokens"]),
                cached_tokens=0,
                output_tokens=int(out["output_tokens"]),
                ttft_ms=float(out["ttft_ms"]),
                tpot_ms=float(out["tpot_ms"]),
            )
        finally:
            with self._inflight_lock:
                self._inflight -= 1

    def serve_chat_stream(
        self,
        messages: list[dict[str, Any]],
        *,
        params: SamplingParams | None = None,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 64,
        temperature: float = 0.0,
    ):
        with self.lock:
            _, w = self._require_deployed()
            prompt = w.format_chat(messages, tools=tools)
        yield from self.serve_stream(prompt, params=params, max_tokens=max_tokens, temperature=temperature)

    def _collect_stream(self, stream) -> dict[str, Any]:
        pieces: list[str] = []
        tok_ids: list[int] = []
        last: TokenDelta | None = None
        for d in stream:
            if d.text:
                pieces.append(d.text)
            if d.token_id is not None:
                tok_ids.append(d.token_id)
            last = d
        text = "".join(pieces)
        if last is None:
            return {
                "token_ids": [],
                "text": "",
                "finish_reason": "stop",
                "prompt_tokens": 0,
                "cached_tokens": 0,
                "output_tokens": 0,
                "ttft_ms": 0.0,
                "tpot_ms": 0.0,
            }
        ttft = round(float(last.ttft_ms or 0.0), 3)
        tpot = round(float(last.tpot_ms if last.tpot_ms is not None else ttft), 3)
        return {
            "token_ids": tok_ids,
            "text": text,
            "finish_reason": last.finish_reason or "length",
            "prompt_tokens": int(last.prompt_tokens),
            "cached_tokens": int(last.cached_tokens),
            "output_tokens": int(last.output_tokens),
            "ttft_ms": ttft,
            "tpot_ms": tpot,
        }

    def serve_chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 64,
        temperature: float = 0.0,
        params: SamplingParams | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        return self._collect_stream(
            self.serve_chat_stream(
                messages,
                params=params,
                tools=tools,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        )

    def serve_completion(
        self,
        prompt: str | list[int],
        *,
        max_tokens: int = 64,
        temperature: float = 0.0,
        params: SamplingParams | None = None,
    ) -> dict[str, Any]:
        return self._collect_stream(
            self.serve_stream(prompt, params=params, max_tokens=max_tokens, temperature=temperature)
        )


# ---------------------------------------------------------------------- HTTP Servers
def _send_json(handler: BaseHTTPRequestHandler, code: int, payload: Any, *, cors: bool = False) -> None:
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(code)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    if cors:
        handler.send_header("Access-Control-Allow-Origin", "*")
        handler.send_header("Access-Control-Allow-Headers", "*")
        handler.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
    handler.end_headers()
    handler.wfile.write(body)


def _begin_sse(handler: BaseHTTPRequestHandler) -> None:
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("Connection", "close")
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.send_header("Access-Control-Allow-Headers", "*")
    handler.end_headers()


def _send_sse_event(handler: BaseHTTPRequestHandler, payload: dict[str, Any] | str) -> None:
    data = payload if isinstance(payload, str) else json.dumps(payload)
    handler.wfile.write(f"data: {data}\n\n".encode())
    handler.wfile.flush()


def _read_json(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
    n = int(handler.headers.get("Content-Length", "0"))
    if n <= 0:
        return {}
    return json.loads(handler.rfile.read(n).decode("utf-8"))


class _ControlHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr: tuple[str, int], state: AmberDaemonState, *, token: str | None = None, shutdown_cb=None):
        self.state = state
        self.token = token
        self.shutdown_cb = shutdown_cb
        super().__init__(addr, _ControlHandler)


class _ControlHandler(BaseHTTPRequestHandler):
    server: _ControlHTTPServer  # ty: ignore[incompatible-mutable-override]

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write(f"[amberd:ctrl] {format % args}\n")
        sys.stderr.flush()

    def _auth(self) -> bool:
        tok = self.server.token
        if not tok or self.headers.get("Authorization") == f"Bearer {tok}":
            return True
        _send_json(self, 401, {"error": "unauthorized"})
        return False

    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path == "/health":
            if self.server.state._reloading:
                _send_json(
                    self,
                    503,
                    {"ready": False, "state": "reloading", "deployed": self.server.state.active_deployment is not None},
                )
            else:
                _send_json(
                    self,
                    200,
                    {"ready": True, "state": "ready", "deployed": self.server.state.active_deployment is not None},
                )
            return
        if not self._auth():
            return
        try:
            if parsed.path == "/info":
                _send_json(self, 200, self.server.state.info())
            elif parsed.path == "/status":
                _send_json(self, 200, self.server.state.status())
            elif parsed.path == "/telemetry":
                qs = urllib.parse.parse_qs(parsed.query)
                win = float(qs["window"][0]) if "window" in qs else None
                _send_json(self, 200, self.server.state.telemetry.snapshot(window_seconds=win))
            elif parsed.path == "/board":
                qs = urllib.parse.parse_qs(parsed.query)
                limit = int(qs.get("limit", ["20"])[0])
                _send_json(self, 200, self.server.state.board_entries(limit=limit))
            elif parsed.path == "/source":
                _send_json(self, 200, self.server.state.get_source())
            elif parsed.path == "/notes":
                qs = urllib.parse.parse_qs(parsed.query)
                limit = int(qs.get("limit", ["30"])[0])
                kind = qs.get("kind", [None])[0]
                _send_json(self, 200, self.server.state.list_notes(limit=limit, kind=kind))
            else:
                _send_json(self, 404, {"error": f"unknown route {parsed.path}"})
        except Exception as exc:
            _send_json(self, 500, {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})

    def do_POST(self) -> None:
        if not self._auth():
            return
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path == "/shutdown":
            _send_json(self, 200, {"stopped": True})
            if self.server.shutdown_cb:
                threading.Timer(0.1, self.server.shutdown_cb).start()
            return
        try:
            body = _read_json(self)
            st = self.server.state
            if parsed.path == "/deploy":
                out = st.deploy(
                    files=body.get("files"),
                    package_dir=body.get("package_dir"),
                    regime=body.get("regime"),
                    prepare_baseline=bool(body.get("prepare_baseline", True)),
                )
            elif parsed.path == "/prepare":
                out = st.ensure_prepared()
            elif parsed.path == "/target":
                out = st.set_target(
                    from_telemetry=bool(body.get("from_telemetry", False)),
                    weights=body.get("weights"),
                    regime=body.get("regime"),
                    name=body.get("name"),
                )
            elif parsed.path == "/profile":
                out = st.profile(key=body.get("key"), top=int(body.get("top", 10)))
            elif parsed.path == "/eval":
                out = st.evaluate(
                    body["name"],
                    body.get("source"),
                    mode=body.get("mode", "tolerant"),
                    commit=bool(body.get("commit", True)),
                    agent_id=body.get("agent_id", "byoa"),
                    hypothesis=body.get("hypothesis", ""),
                    replaces=body.get("replaces"),
                    profile=body.get("profile"),
                    base_hash=body.get("base_hash"),
                )
            elif parsed.path == "/notes":
                out = st.post_note(
                    body=body["body"],
                    agent=body.get("agent", "byoa"),
                    kind=body.get("kind", "note"),
                    tags=body.get("tags"),
                )
            elif parsed.path == "/revert":
                out = st.revert(body["name"])
            elif parsed.path == "/reset-board":
                out = st.reset_board()
            elif parsed.path == "/promote":
                out = st.promote()
            elif parsed.path == "/rollback":
                out = st.rollback()
            elif parsed.path == "/restart":
                out = st.restart()
            elif parsed.path == "/verify-bench":
                out = st.verify_bench(body["cmd"], timeout_seconds=int(body.get("timeout_seconds", 600)))
            elif parsed.path == "/emit":
                out = st.emit(body["out_dir"])
            else:
                _send_json(self, 404, {"error": f"unknown route {parsed.path}"})
                return
            _send_json(self, 200, out)
        except Exception as exc:
            _send_json(self, 500, {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})


class _ServingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr: tuple[str, int], state: AmberDaemonState):
        self.state = state
        super().__init__(addr, _ServingHandler)


class _ServingHandler(BaseHTTPRequestHandler):
    server: _ServingHTTPServer  # ty: ignore[incompatible-mutable-override]

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write(f"[amberd:serve] {format % args}\n")
        sys.stderr.flush()

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        dep = self.server.state.active_deployment
        if parsed.path == "/health":
            if dep is None:
                _send_json(self, 503, {"ready": False, "state": "idle_no_deployment"}, cors=True)
            else:
                _send_json(
                    self,
                    200,
                    {
                        "ready": True,
                        "model": dep["name"],
                        "revision": dep["revision"],
                        "baseline_prepared": self.server.state.baseline_prepared,
                        "prefix_cache": self.server.state.prefix_cache.stats(),
                    },
                    cors=True,
                )
            return
        if parsed.path == "/v1/models":
            data = []
            if dep is not None:
                data.append(
                    {"id": dep["name"], "object": "model", "owned_by": "amberd", "checkpoint": dep["checkpoint"]}
                )
            _send_json(self, 200, {"object": "list", "data": data}, cors=True)
            return
        _send_json(self, 404, {"error": f"unknown route {parsed.path}"}, cors=True)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        dep = self.server.state.active_deployment
        if dep is None:
            _send_json(self, 503, {"error": "no model deployed; deploy via `amber deploy <pkg_dir>`"}, cors=True)
            return
        try:
            body = _read_json(self)
            params = SamplingParams.from_dict(body)
            stream_mode = bool(body.get("stream", False))
            include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))
            now = int(time.time())

            if parsed.path == "/v1/completions":
                req_id = f"cmpl-{uuid.uuid4().hex[:12]}"
                prompt = body.get("prompt", "")
                if stream_mode:
                    _begin_sse(self)
                    last_d: TokenDelta | None = None
                    try:
                        for d in self.server.state.serve_stream(prompt, params=params):
                            last_d = d
                            if d.text or d.finish_reason is not None:
                                _send_sse_event(
                                    self,
                                    {
                                        "id": req_id,
                                        "object": "text_completion",
                                        "created": now,
                                        "model": dep["name"],
                                        "choices": [{"index": 0, "text": d.text, "finish_reason": d.finish_reason}],
                                    },
                                )
                        if include_usage and last_d is not None:
                            ttft = round(float(last_d.ttft_ms or 0.0), 3)
                            tpot = round(float(last_d.tpot_ms if last_d.tpot_ms is not None else ttft), 3)
                            _send_sse_event(
                                self,
                                {
                                    "id": req_id,
                                    "object": "text_completion",
                                    "created": now,
                                    "model": dep["name"],
                                    "choices": [],
                                    "usage": {
                                        "prompt_tokens": last_d.prompt_tokens,
                                        "completion_tokens": last_d.output_tokens,
                                        "total_tokens": last_d.prompt_tokens + last_d.output_tokens,
                                        "prompt_tokens_details": {"cached_tokens": last_d.cached_tokens},
                                    },
                                    "amber_metrics": {
                                        "ttft_ms": ttft,
                                        "tpot_ms": tpot,
                                        "cached_tokens": last_d.cached_tokens,
                                    },
                                },
                            )
                        _send_sse_event(self, "[DONE]")
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    except Exception as exc:
                        try:
                            _send_sse_event(self, {"error": f"{type(exc).__name__}: {exc}"})
                            _send_sse_event(self, "[DONE]")
                        except Exception:
                            pass
                    return

                res = self.server.state.serve_completion(prompt, params=params)
                _send_json(
                    self,
                    200,
                    {
                        "id": req_id,
                        "object": "text_completion",
                        "created": now,
                        "model": dep["name"],
                        "choices": [
                            {
                                "index": 0,
                                "text": res["text"],
                                "finish_reason": res.get("finish_reason", "length"),
                            }
                        ],
                        "usage": {
                            "prompt_tokens": res["prompt_tokens"],
                            "completion_tokens": res["output_tokens"],
                            "total_tokens": res["prompt_tokens"] + res["output_tokens"],
                            "prompt_tokens_details": {"cached_tokens": res.get("cached_tokens", 0)},
                        },
                        "amber_metrics": {
                            "ttft_ms": res["ttft_ms"],
                            "tpot_ms": res["tpot_ms"],
                            "cached_tokens": res.get("cached_tokens", 0),
                        },
                    },
                    cors=True,
                )
                return

            if parsed.path == "/v1/chat/completions":
                req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
                messages = body.get("messages", [])
                tools = body.get("tools")
                if stream_mode:
                    _begin_sse(self)
                    last_d = None
                    sent_role = False
                    try:
                        for d in self.server.state.serve_chat_stream(messages, params=params, tools=tools):
                            last_d = d
                            delta_obj: dict[str, Any] = {}
                            if not sent_role:
                                delta_obj["role"] = "assistant"
                                sent_role = True
                            if d.text:
                                delta_obj["content"] = d.text
                            if delta_obj or d.finish_reason is not None:
                                _send_sse_event(
                                    self,
                                    {
                                        "id": req_id,
                                        "object": "chat.completion.chunk",
                                        "created": now,
                                        "model": dep["name"],
                                        "choices": [{"index": 0, "delta": delta_obj, "finish_reason": d.finish_reason}],
                                    },
                                )
                        if include_usage and last_d is not None:
                            ttft = round(float(last_d.ttft_ms or 0.0), 3)
                            tpot = round(float(last_d.tpot_ms if last_d.tpot_ms is not None else ttft), 3)
                            _send_sse_event(
                                self,
                                {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": now,
                                    "model": dep["name"],
                                    "choices": [],
                                    "usage": {
                                        "prompt_tokens": last_d.prompt_tokens,
                                        "completion_tokens": last_d.output_tokens,
                                        "total_tokens": last_d.prompt_tokens + last_d.output_tokens,
                                        "prompt_tokens_details": {"cached_tokens": last_d.cached_tokens},
                                    },
                                    "amber_metrics": {
                                        "ttft_ms": ttft,
                                        "tpot_ms": tpot,
                                        "cached_tokens": last_d.cached_tokens,
                                    },
                                },
                            )
                        _send_sse_event(self, "[DONE]")
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    except Exception as exc:
                        try:
                            _send_sse_event(self, {"error": f"{type(exc).__name__}: {exc}"})
                            _send_sse_event(self, "[DONE]")
                        except Exception:
                            pass
                    return

                res = self.server.state.serve_chat_completion(messages, params=params, tools=tools)
                reasoning, content = _split_reasoning(res["text"])
                msg_obj: dict[str, Any] = {"role": "assistant", "content": content}
                if reasoning is not None:
                    msg_obj["reasoning_content"] = reasoning
                _send_json(
                    self,
                    200,
                    {
                        "id": req_id,
                        "object": "chat.completion",
                        "created": now,
                        "model": dep["name"],
                        "choices": [
                            {
                                "index": 0,
                                "message": msg_obj,
                                "finish_reason": res.get("finish_reason", "length"),
                            }
                        ],
                        "usage": {
                            "prompt_tokens": res["prompt_tokens"],
                            "completion_tokens": res["output_tokens"],
                            "total_tokens": res["prompt_tokens"] + res["output_tokens"],
                            "prompt_tokens_details": {"cached_tokens": res.get("cached_tokens", 0)},
                        },
                        "amber_metrics": {
                            "ttft_ms": res["ttft_ms"],
                            "tpot_ms": res["tpot_ms"],
                            "cached_tokens": res.get("cached_tokens", 0),
                        },
                    },
                    cors=True,
                )
                return

            _send_json(self, 404, {"error": f"unknown route {parsed.path}"}, cors=True)
        except Exception as exc:
            _send_json(
                self, 500, {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}, cors=True
            )


class AmberDaemon:
    """Runs both the Control Plane (:8765) and Serving Plane (:8000) HTTP servers in one process."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        control_port: int = 8765,
        serve_port: int = 8000,
        state_dir: str | Path | None = None,
        token: str | None = None,
        initial_package: str | Path | None = None,
        prepare_baseline: bool = True,
        drift_threshold: float = 0.20,
        min_samples_for_drift: int = 5,
        require_base_hash: bool = True,
        redact_heldout: bool = True,
        max_batch_size: int | None = None,
        prefix_cache_size: int = 4,
    ):
        self.host = host
        self.token = token
        self.state = AmberDaemonState(
            state_dir=state_dir,
            serve_url=f"http://{host}:{serve_port}",
            drift_threshold=drift_threshold,
            min_samples_for_drift=min_samples_for_drift,
            require_base_hash=require_base_hash,
            redact_heldout=redact_heldout,
            max_batch_size=max_batch_size,
            prefix_cache_size=prefix_cache_size,
        )
        self.serve_httpd = _ServingHTTPServer((host, serve_port), self.state)
        actual_serve_port = self.serve_httpd.server_address[1]
        self.state.serve_url = f"http://{host}:{actual_serve_port}"
        self.ctrl_httpd = _ControlHTTPServer((host, control_port), self.state, token=token, shutdown_cb=self.stop)
        self.control_port = self.ctrl_httpd.server_address[1]
        self.serve_port = actual_serve_port
        self._threads: list[threading.Thread] = []
        if initial_package:
            self.state.deploy(package_dir=str(initial_package), prepare_baseline=prepare_baseline)

    def start_background(self) -> None:
        t_serve = threading.Thread(target=self.serve_httpd.serve_forever, daemon=True)
        t_ctrl = threading.Thread(target=self.ctrl_httpd.serve_forever, daemon=True)
        t_serve.start()
        t_ctrl.start()
        self._threads = [t_serve, t_ctrl]

    def stop(self) -> None:
        self.state._stop_scheduler()
        self.ctrl_httpd.shutdown()
        self.serve_httpd.shutdown()
        self.ctrl_httpd.server_close()
        self.serve_httpd.server_close()
        if self.state.eng is not None:
            try:
                self.state.eng.close()
            except Exception:
                pass

    def serve_forever(self) -> None:
        t_serve = threading.Thread(target=self.serve_httpd.serve_forever, daemon=True)
        t_serve.start()
        sys.stderr.write(
            f"[amberd] control=http://{self.host}:{self.control_port} | serve=http://{self.host}:{self.serve_port} | state={self.state.state_dir}\n"
        )
        sys.stderr.flush()
        try:
            self.ctrl_httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()


class DaemonClient:
    """Stdlib HTTP client for `amber` CLI talking to `amberd`."""

    def __init__(self, url: str, *, token: str | None = None, timeout: float | None = None):
        self.url = url.rstrip("/")
        self.token = token
        if timeout is None:
            timeout = float(os.environ.get("AMBER_TIMEOUT", "1800"))
        self.timeout = float(timeout)

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        headers = {"Accept": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self.url + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                detail = json.loads(raw)
            except Exception:
                detail = raw
            raise RuntimeError(f"HTTP {exc.code} from {self.url}{path}: {detail}") from None
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Cannot reach amberd at {self.url}{path}: {exc}") from None

    def health(self) -> dict[str, Any]:
        return self._req("GET", "/health")

    def info(self) -> dict[str, Any]:
        return self._req("GET", "/info")

    def status(self) -> dict[str, Any]:
        return self._req("GET", "/status")

    def telemetry(self, window: float | None = None) -> dict[str, Any]:
        q = f"?window={window}" if window is not None else ""
        return self._req("GET", "/telemetry" + q)

    def board_entries(self, limit: int = 20) -> list[dict[str, Any]]:
        return self._req("GET", f"/board?limit={int(limit)}")

    def get_source(self) -> dict[str, Any]:
        return self._req("GET", "/source")

    def post_note(
        self, body: str, *, agent: str = "byoa", kind: str = "note", tags: list[str] | None = None
    ) -> dict[str, Any]:
        return self._req("POST", "/notes", {"body": body, "agent": agent, "kind": kind, "tags": tags or []})

    def list_notes(self, *, limit: int = 30, kind: str | None = None) -> list[dict[str, Any]]:
        q = f"?limit={int(limit)}" + (f"&kind={urllib.parse.quote(kind)}" if kind else "")
        return self._req("GET", "/notes" + q)

    def deploy(
        self,
        *,
        files: dict[str, str] | None = None,
        package_dir: str | None = None,
        regime: str | None = None,
        prepare_baseline: bool = True,
    ) -> dict[str, Any]:
        return self._req(
            "POST",
            "/deploy",
            {"files": files, "package_dir": package_dir, "regime": regime, "prepare_baseline": prepare_baseline},
        )

    def prepare(self) -> dict[str, Any]:
        return self._req("POST", "/prepare", {})

    def set_target(
        self,
        *,
        from_telemetry: bool = False,
        weights: dict[str, float] | None = None,
        regime: str | None = None,
        name: str | None = None,
    ) -> dict[str, Any]:
        return self._req(
            "POST", "/target", {"from_telemetry": from_telemetry, "weights": weights, "regime": regime, "name": name}
        )

    def profile(self, key: str | None = None, top: int = 10) -> list[dict[str, Any]]:
        return self._req("POST", "/profile", {"key": key, "top": top})

    def evaluate(
        self,
        name: str,
        source: str | None,
        *,
        mode: str = "tolerant",
        commit: bool = True,
        agent_id: str = "byoa",
        hypothesis: str = "",
        replaces: str | None = None,
        profile: str | None = None,
        base_hash: str | None = None,
    ) -> dict[str, Any]:
        return self._req(
            "POST",
            "/eval",
            {
                "name": name,
                "source": source,
                "mode": mode,
                "commit": commit,
                "agent_id": agent_id,
                "hypothesis": hypothesis,
                "replaces": replaces,
                "profile": profile,
                "base_hash": base_hash,
            },
        )

    def revert(self, name: str) -> dict[str, Any]:
        return self._req("POST", "/revert", {"name": name})

    def reset_board(self) -> dict[str, Any]:
        return self._req("POST", "/reset-board", {})

    def promote(self) -> dict[str, Any]:
        return self._req("POST", "/promote", {})

    def rollback(self) -> dict[str, Any]:
        return self._req("POST", "/rollback", {})

    def restart(self) -> dict[str, Any]:
        return self._req("POST", "/restart", {})

    def verify_bench(self, cmd: str, *, timeout_seconds: int = 600) -> dict[str, Any]:
        return self._req("POST", "/verify-bench", {"cmd": cmd, "timeout_seconds": timeout_seconds})

    def emit(self, out_dir: str) -> dict[str, Any]:
        return self._req("POST", "/emit", {"out_dir": out_dir})

    def shutdown(self) -> dict[str, Any]:
        return self._req("POST", "/shutdown", {})
