"""Local HTTP persistent worker + supervisor + stdlib HTTP client for Amber.

Run on any GPU machine (zero extra dependencies beyond Resin + torch):
    amber serve --plugin printed_llm --package printed/qwen4_35b_a3b_fp8_h100 --host 127.0.0.1 --port 8765

Talk to it from the CLI (locally or over an SSH tunnel):
    AMBER_URL=http://127.0.0.1:8765 amber status
    AMBER_URL=http://127.0.0.1:8765 amber eval --files kernels.py --name fused_norm

Architecture:
- `serve()` runs a tiny parent supervisor that spawns `--child` and restarts it ONLY when the child exits with
  RECYCLE_EXIT_CODE (75) after detecting worker degradation (CUDA context drift). On recycle, the new OS process
  starts with a clean CUDA context and replays the committed stack from the JSON board file.
- The child binds the HTTP socket immediately and boots while holding `service.lock`, so `/health` responds
  immediately (`503 booting` -> `200 ready`) while RPC calls wait seamlessly for boot/recycle to finish.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .worker import AmberService, JsonBoard

RECYCLE_EXIT_CODE = 75


def default_board_path(plugin: str) -> Path:
    env = os.environ.get("AMBER_BOARD")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".amber" / f"board-{plugin.replace('_', '-')}.json"


class _AmberHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr: tuple[str, int], service: AmberService, token: str | None = None):
        self.service = service
        self.token = token
        self.ready = threading.Event()
        self.boot_done = threading.Event()
        self.boot_error: str | None = None
        super().__init__(addr, _Handler)


class _Handler(BaseHTTPRequestHandler):
    server: _AmberHTTPServer  # ty: ignore[incompatible-mutable-override]

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write(f"[amber] {self.address_string()} - {format % args}\n")
        sys.stderr.flush()

    def _send(self, code: int, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _check_auth(self) -> bool:
        tok = self.server.token
        if not tok:
            return True
        if self.headers.get("Authorization") == f"Bearer {tok}":
            return True
        self._send(401, {"error": "unauthorized"})
        return False

    def _read_json(self) -> dict[str, Any]:
        n = int(self.headers.get("Content-Length", "0"))
        if n <= 0:
            return {}
        return json.loads(self.rfile.read(n).decode("utf-8"))

    def _ensure_ready(self) -> bool:
        self.server.boot_done.wait()
        if self.server.boot_error:
            self._send(500, {"error": f"worker boot failed: {self.server.boot_error}"})
            return False
        return True

    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path == "/health":
            if self.server.boot_error:
                self._send(500, {"ready": False, "state": "failed", "error": self.server.boot_error})
            elif not self.server.ready.is_set():
                self._send(503, {"ready": False, "state": "booting", "plugin": self.server.service.plugin})
            else:
                self._send(
                    200,
                    {
                        "ready": True,
                        "state": "ready",
                        "plugin": self.server.service.plugin,
                        "gpu": self.server.service.gpu,
                    },
                )
            return

        if not self._check_auth() or not self._ensure_ready():
            return
        try:
            if parsed.path == "/status":
                self._send(200, self.server.service.status())
            elif parsed.path == "/board":
                qs = urllib.parse.parse_qs(parsed.query)
                limit = int(qs.get("limit", ["20"])[0])
                self._send(200, self.server.service.board_entries(limit=limit))
            else:
                self._send(404, {"error": f"unknown route {parsed.path}"})
        except Exception as exc:
            self._send(500, {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        if not self._check_auth():
            return
        if parsed.path == "/shutdown":
            self._send(200, {"stopped": True})
            threading.Timer(0.2, os._exit, args=(0,)).start()
            return

        if not self._ensure_ready():
            return
        try:
            body = self._read_json()
            if parsed.path == "/profile":
                out = self.server.service.profile(key=body.get("key"), top=int(body.get("top", 10)))
            elif parsed.path == "/eval":
                out = self.server.service.evaluate(
                    body["name"],
                    body.get("source"),
                    mode=body.get("mode", "tolerant"),
                    commit=bool(body.get("commit", True)),
                    agent_id=body.get("agent_id", "byoa"),
                    hypothesis=body.get("hypothesis", ""),
                    replaces=body.get("replaces"),
                    profile=body.get("profile"),
                )
            elif parsed.path == "/emit":
                out = self.server.service.emit(body["out_dir"])
            elif parsed.path == "/revert":
                out = self.server.service.revert(body["name"])
            elif parsed.path == "/reset-board":
                out = self.server.service.reset_board()
            else:
                self._send(404, {"error": f"unknown route {parsed.path}"})
                return
            self._send(200, out)
        except Exception as exc:
            self._send(500, {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})


def _run_child(
    plugin: str,
    host: str,
    port: int,
    board_path: Path,
    token: str | None,
    regime: str | None = None,
    package_dir: Path | None = None,
) -> int:
    def _recycle() -> None:
        sys.stderr.write("[amber] worker degraded; exiting for supervisor restart\n")
        sys.stderr.flush()
        threading.Timer(0.5, os._exit, args=(RECYCLE_EXIT_CODE,)).start()

    service = AmberService(
        plugin,
        JsonBoard(board_path),
        on_degraded=_recycle,
        regime=regime,
        package_dir=package_dir,
    )
    httpd = _AmberHTTPServer((host, port), service, token=token)

    def _on_signal(signum: int, _frame: Any) -> None:
        sys.stderr.write(f"[amber] received signal {signum}, shutting down\n")
        sys.stderr.flush()
        service.shutdown()
        os._exit(0)

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    def _boot() -> None:
        with service.lock:
            try:
                sys.stderr.write(f"[amber] booting plugin={plugin} board={board_path} on http://{host}:{port}\n")
                sys.stderr.flush()
                service.boot()
                httpd.ready.set()
                eng = service.eng
                inc_ms = eng.incumbent_ms if eng is not None else None
                committed = eng.committed_names if eng is not None else []
                sys.stderr.write(
                    f"[amber] ready in {service.boot_seconds}s | gpu={service.gpu} | "
                    f"incumbent={inc_ms} ms | committed={committed}\n"
                )
                sys.stderr.flush()
            except Exception as exc:
                httpd.boot_error = f"{type(exc).__name__}: {exc}"
                traceback.print_exc(file=sys.stderr)
                sys.stderr.flush()
                threading.Timer(0.5, os._exit, args=(1,)).start()
            finally:
                httpd.boot_done.set()

    threading.Thread(target=_boot, daemon=True).start()
    httpd.serve_forever()
    return 0


def serve(
    plugin: str,
    host: str = "127.0.0.1",
    port: int = 8765,
    board_path: Path | None = None,
    token: str | None = None,
    regime: str | None = None,
    package_dir: Path | None = None,
) -> int:
    """Supervisor loop: keeps one child worker alive and restarts it cleanly on RECYCLE_EXIT_CODE."""
    bp = board_path or default_board_path(plugin)
    cmd = [
        sys.executable,
        "-m",
        "amberlib.local_worker",
        "--child",
        "--plugin",
        plugin,
        "--host",
        host,
        "--port",
        str(port),
        "--board",
        str(bp),
    ]
    if regime:
        cmd.extend(["--regime", regime])
    if package_dir:
        cmd.extend(["--package", str(package_dir)])
    env = os.environ.copy()
    if token:
        env["AMBER_TOKEN"] = token

    child: subprocess.Popen | None = None

    def _forward(signum: int, _frame: Any) -> None:
        if child is not None and child.poll() is None:
            child.send_signal(signum)
        sys.exit(0)

    signal.signal(signal.SIGINT, _forward)
    signal.signal(signal.SIGTERM, _forward)

    while True:
        child = subprocess.Popen(cmd, env=env)
        rc = child.wait()
        if rc == RECYCLE_EXIT_CODE:
            sys.stderr.write("[amber-supervisor] recycling worker with fresh CUDA process...\n")
            sys.stderr.flush()
            time.sleep(0.5)
            continue
        return rc


class HttpWorkerClient:
    """Stdlib HTTP client mirroring the AmberWorker RPC surface."""

    def __init__(self, url: str, *, token: str | None = None, timeout: float = 900.0):
        self.url = url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        headers = {"Accept": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self.url + path, data=data, headers=headers, method=method)

        last_err: Exception | None = None
        for attempt in range(4):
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
                last_err = exc
                # Brief retry covers the ~0.5s socket handoff window during degraded-worker recycle.
                if attempt < 3:
                    time.sleep(0.5)
                    continue
        raise RuntimeError(f"Cannot reach Amber worker at {self.url}{path}: {last_err}") from None

    def health(self) -> dict[str, Any]:
        return self._req("GET", "/health")

    def status(self) -> dict[str, Any]:
        return self._req("GET", "/status")

    def board_entries(self, limit: int = 20) -> list[dict[str, Any]]:
        return self._req("GET", f"/board?limit={int(limit)}")

    def reset_board(self) -> dict[str, Any]:
        return self._req("POST", "/reset-board", {})

    def revert(self, name: str) -> dict[str, Any]:
        return self._req("POST", "/revert", {"name": name})

    def profile(self, key: str | None = None, top: int = 10) -> list[dict[str, Any]]:
        return self._req("POST", "/profile", {"key": key, "top": top})

    def emit(self, out_dir: str) -> dict[str, Any]:
        return self._req("POST", "/emit", {"out_dir": out_dir})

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
            },
        )

    def shutdown(self) -> dict[str, Any]:
        return self._req("POST", "/shutdown", {})


def _main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m amberlib.local_worker")
    p.add_argument("--plugin", default=os.environ.get("AMBER_PLUGIN", "printed_llm"))
    p.add_argument(
        "--package", type=Path, default=Path(os.environ["AMBER_PACKAGE"]) if os.environ.get("AMBER_PACKAGE") else None
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--board", type=Path, default=None)
    p.add_argument("--regime", default=os.environ.get("AMBER_REGIME"))
    p.add_argument("--token", default=os.environ.get("AMBER_TOKEN"))
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    bp = a.board or default_board_path(a.plugin)
    if a.child:
        sys.exit(_run_child(a.plugin, a.host, a.port, bp, a.token, regime=a.regime, package_dir=a.package))
    sys.exit(serve(a.plugin, a.host, a.port, bp, a.token, regime=a.regime, package_dir=a.package))


if __name__ == "__main__":
    _main()
