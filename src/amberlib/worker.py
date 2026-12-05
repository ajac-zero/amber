"""Shared persistent worker service and file-backed board for Amber.

Used by both the local HTTP worker (local_worker.py) and the Modal worker (modal_app.py) so both backends
expose identical semantics, board persistence, stack replay on boot, and degraded-worker recycling.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any


class JsonBoard:
    """Thread-safe, atomically-written JSON board mirroring modal.Dict's .get() / __setitem__() API."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()
        self._lock = threading.Lock()
        self._data: dict[str, Any] = {}
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text())
            except Exception:
                self._data = {}

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._data.get(key, default)

    def __setitem__(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = value
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(self._data, indent=2))
            os.replace(tmp, self.path)


def _gpu_name() -> str | None:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return None


class AmberService:
    """Stateful wrapper around Engine + persistent board, serialized by a single GPU lock."""

    def __init__(
        self,
        plugin: str,
        board: Any,
        *,
        on_degraded: Callable[[], None] | None = None,
        regime: str | None = None,
        package_dir: str | Path | None = None,
    ):
        self.plugin = plugin
        self.board = board
        self.on_degraded = on_degraded
        self.regime = regime
        self.package_dir = str(package_dir) if package_dir else None
        self.lock = threading.Lock()
        self.eng = None
        self.prep: dict[str, Any] | None = None
        self.replay_error: str | None = None
        self.boot_seconds: float | None = None
        self.gpu: str | None = None

    def boot(self) -> None:
        from amberlib.engine import Engine
        from amberlib.plugins import load_workload

        t0 = time.monotonic()
        self.gpu = _gpu_name()
        self.eng = Engine(load_workload(self.plugin, package_dir=self.package_dir), regime=self.regime)
        self.prep = self.eng.prepare()
        self.replay_error = None
        saved = list(self.board.get("stack", []))
        if saved:
            try:
                self.eng.rebuild(saved)
            except Exception as exc:
                self.replay_error = f"{type(exc).__name__}: {exc}"
                self.board["stack"] = []
        self.boot_seconds = round(time.monotonic() - t0, 1)

    def shutdown(self) -> None:
        if self.eng is not None:
            self.eng.close()
            self.eng = None

    def _require_eng(self):
        if self.eng is None:
            raise RuntimeError("AmberService not booted")
        return self.eng

    def status(self) -> dict[str, Any]:
        with self.lock:
            eng = self._require_eng()
            return {
                "plugin": self.plugin,
                "regime": self.regime or "uniform",
                "gpu": self.gpu,
                "boot_seconds": self.boot_seconds,
                "baseline": self.prep,
                "incumbent_ms": eng.incumbent_ms,
                "committed": list(eng.committed_names),
                "tolerance_budget": eng.inc_budget,
                "stack_replayed_from_board": self.replay_error is None and bool(self.board.get("stack")),
                "replay_error": self.replay_error,
                "board_entries": len(self.board.get("entries", [])),
            }

    def board_entries(self, limit: int = 20) -> list[dict[str, Any]]:
        entries = list(self.board.get("entries", []))
        return entries[-limit:] if limit > 0 else entries

    def reset_board(self) -> dict[str, Any]:
        with self.lock:
            eng = self._require_eng()
            self.board["entries"] = []
            self.board["stack"] = []
            eng.rebuild([])
            return {"cleared": True, "incumbent_ms": eng.incumbent_ms}

    def revert(self, name: str) -> dict[str, Any]:
        with self.lock:
            eng = self._require_eng()
            out = eng.revert(name)
            self.board["stack"] = eng.snapshot()
            return out

    def profile(self, key: str | None = None, top: int = 10) -> list[dict[str, Any]]:
        with self.lock:
            eng = self._require_eng()
            k = tuple(int(x) for x in key.split("x")) if key else None
            return eng.profile(k, top=top)

    def emit(self, out_dir: str) -> dict[str, Any]:
        with self.lock:
            eng = self._require_eng()
            return eng.emit(out_dir)

    def evaluate(
        self,
        name: str,
        source: str | None,
        mode: str = "tolerant",
        commit: bool = True,
        agent_id: str = "byoa",
        hypothesis: str = "",
        replaces: str | None = None,
        profile: str | None = None,
    ) -> dict[str, Any]:
        with self.lock:
            eng = self._require_eng()
            start_ts = round(time.time(), 3)
            pk = None
            if profile:
                pk = eng.w.keys()[-1] if profile == "last" else tuple(int(x) for x in profile.split("x"))
            res = eng.evaluate(name, source, mode=mode, commit=commit, replaces=replaces, profile_key=pk)
            end_ts = round(time.time(), 3)
            self.board["stack"] = eng.snapshot()
            degraded = eng.degraded
            if degraded:
                res["worker_recycled"] = True
                res["note"] = (
                    "worker degraded (" + degraded + "); it is restarting now and the committed stack is replayed "
                    "from the board on the next call (about the boot time). Re-run the eval after that."
                )
            res["agent_id"] = agent_id
            res["hypothesis"] = hypothesis
            res["incumbent_ms"] = eng.incumbent_ms
            res["committed_patches"] = list(eng.committed_names)
            entries = list(self.board.get("entries", []))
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
                    "status": res["status"],
                    "gain_pct": res["gain_vs_incumbent_pct"],
                    "score_ms": res["score_ms"],
                    "strict_pass": (res["verdicts"] or {}).get("strict", {}).get("passed"),
                    "tolerant_pass": (res["verdicts"] or {}).get("tolerant", {}).get("passed"),
                    "incremental_pass": ((res["verdicts"] or {}).get("incremental") or {}).get("passed"),
                    "guard_pass": (
                        ((res["verdicts"] or {}).get("guard") or {})
                        .get("strict" if mode == "strict" else "tolerant", {})
                        .get("passed")
                    ),
                    "committed": res["committed"],
                    "error": (res["error"] or "")[:200] or None,
                }
            )
            self.board["entries"] = entries[-200:]
            if degraded and self.on_degraded is not None:
                self.on_degraded()
            return res
