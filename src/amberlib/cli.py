"""CLI entrypoints for Amber: `amberd` (GPU daemon) and `amber` (model-agnostic agent CLI).

Start the GPU daemon (zero models hardcoded):
  amberd --host 0.0.0.0 --port 8765 --serve-port 8000

Connect any coding agent:
  export AMBER_URL=http://<gpu-host>:8765
  amber info
  amber deploy ./my_printed_model
  amber telemetry
  amber target --from-telemetry
  amber target --shapes 4096x16:0.8,512x16:0.2
  amber profile --key 1024x4
  amber eval --files cand/kernels.py cand/model.py --name fused_norm
  amber eval --files cand/loader.py --name repack_weights
  amber promote
  amber verify-bench --cmd "python eval_bench.py"
  amber rollback
  amber emit ./dist/specialized_model
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from .bootstrap import resolve_package_spec, scaffold_hf_package
from .daemon import AmberDaemon, DaemonClient
from .printed import EDITABLE_FILES, REQUIRED_FILES, encode_bundle_patch


def _parse_shapes(spec: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            k, v = item.split(":", 1)
            out[k.strip()] = float(v.strip())
        else:
            out[item] = 1.0
    if not out:
        raise SystemExit("--shapes must specify at least one CTXxBATCH[:weight] entry")
    return out


def _load_eval_source(patch: Path | None, files: list[Path] | None) -> str:
    if patch is not None and files:
        raise SystemExit("pass either a single patch.py OR --files, not both")
    if files:
        bundle: dict[str, str] = {}
        for fp in files:
            if fp.name not in EDITABLE_FILES:
                raise SystemExit(f"--files entries must be named one of {EDITABLE_FILES}; got {fp.name!r}")
            bundle[fp.name] = fp.read_text()
        return encode_bundle_patch(bundle)
    if patch is None:
        raise SystemExit(
            "eval requires either a patch.py positional argument or --files <loader.py|model.py|kernels.py>"
        )
    return patch.read_text()


def _fmt_num(v: Any, signed: bool = False, digits: int = 4) -> str:
    if v is None:
        return "n/a"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return f"{f:+.{digits}f}" if signed else f"{f:.{digits}f}"


def format_eval_summary(out: dict[str, Any]) -> str:
    """Concise multi-line verdict summary for humans and agents (safe to tail)."""
    name = out.get("name", "?")
    status = str(out.get("status", "unknown")).upper()
    tier = out.get("reload_tier")
    total_s = out.get("total_seconds")
    meta_parts = []
    if out.get("committed"):
        meta_parts.append("committed")
    if tier:
        meta_parts.append(str(tier))
    if total_s is not None:
        meta_parts.append(f"{float(total_s):.1f}s")
    meta = f" ({', '.join(meta_parts)})" if meta_parts else ""
    lines = [f"[amber eval] {name} -> {status}{meta}"]

    if out.get("status") == "rejected_stale_base":
        lines.append(
            f"  stale base: expected={out.get('expected_base_hash')} current={out.get('current_source_hash')} — run `amber pull`"
        )
        return "\n".join(lines)

    score_ms = out.get("score_ms")
    if score_ms is not None:
        timings = out.get("timings") or []
        t_str = ", ".join(
            f"{t['key']}={float(t['median_ms']):.3f}ms"
            for t in timings
            if isinstance(t, dict) and "key" in t and "median_ms" in t
        )
        t_part = f" ({t_str})" if t_str else ""
        inc_g = out.get("gain_vs_incumbent_pct")
        base_g = out.get("gain_vs_baseline_pct")
        g_parts = []
        if inc_g is not None:
            g_parts.append(f"vs incumbent: {float(inc_g):+.2f}%")
        if base_g is not None:
            g_parts.append(f"vs baseline: {float(base_g):+.2f}%")
        g_part = (" | " + " | ".join(g_parts)) if g_parts else ""
        lines.append(f"  score: {float(score_ms):.3f}ms{t_part}{g_part}")
    elif out.get("incumbent_before_ms") is not None:
        inc_b = float(out["incumbent_before_ms"])
        inc_f = out.get("incumbent_fresh_ms")
        drift = out.get("incumbent_drift_pct")
        extra = (
            f" (fresh={float(inc_f):.3f}ms, drift={float(drift):+.2f}%)"
            if inc_f is not None and drift is not None
            else ""
        )
        lines.append(f"  incumbent: {inc_b:.3f}ms{extra}")

    verdicts = out.get("verdicts") or {}
    tol = verdicts.get("tolerant") or {}
    strict = verdicts.get("strict") or {}
    inc = verdicts.get("incremental") or {}
    limits = tol.get("limits") or {}

    # Collect top-level failure reasons across search / guard / heldout
    reasons: list[str] = []
    mode = out.get("verify_mode", "tolerant")
    if mode == "strict" and strict and not strict.get("passed", True):
        reasons.append(f"strict_mismatch(max_abs={strict.get('max_abs')})")
    if mode == "incremental" and inc and not inc.get("passed", True):
        reasons.append(f"incremental_mismatch(max_abs={inc.get('max_abs')})")
    if tol.get("failure_reasons"):
        reasons.extend(str(r) for r in tol["failure_reasons"])
    elif tol.get("reason"):
        reasons.append(str(tol["reason"]))
    guard = (verdicts.get("guard") or {}).get("strict" if mode == "strict" else "tolerant") or {}
    if guard and not guard.get("passed", True):
        g_r = guard.get("failure_reasons") or ([guard["reason"]] if guard.get("reason") else ["guard_failed"])
        reasons.extend(f"guard:{r}" for r in g_r)
    hv = out.get("heldout_verdicts")
    if out.get("status") == "rejected_heldout":
        if isinstance(hv, dict) and hv.get("redacted"):
            fg = hv.get("failed_gates") or []
            if fg:
                reasons.append(f"heldout_failed({','.join(str(x) for x in fg)})")
            else:
                reasons.append("heldout_failed(redacted)")
        elif isinstance(hv, dict):
            hvg = hv.get(mode if mode in hv else "tolerant") or {}
            h_r = hvg.get("failure_reasons") or ([hvg["reason"]] if hvg.get("reason") else ["heldout_failed"])
            reasons.extend(f"heldout:{r}" for r in h_r)
    if reasons:
        lines.append("  failures: " + "; ".join(reasons))

    # CorpusNLLVerifier metrics
    if tol.get("full_vocab_exact"):
        agg_lim = limits.get("max_delta_nll_aggregate")
        dom_lim = limits.get("max_delta_nll_per_domain")
        doc_lim = limits.get("max_delta_nll_per_doc")
        lines.append(
            "  corpus_nll: "
            f"decode={_fmt_num(tol.get('decode_delta_nll'), signed=True)} (<={agg_lim}) "
            f"prefill={_fmt_num(tol.get('prefill_delta_nll'), signed=True)} (<={agg_lim}) "
            f"domain={_fmt_num(tol.get('worst_domain_delta_nll'), signed=True)} (<={dom_lim}) "
            f"max_doc={_fmt_num(tol.get('max_doc_delta_nll'), signed=True)} (<={doc_lim})"
        )
        p_agg = tol.get("parity_agg_abs_diff")
        p_agg_lim = tol.get("parity_agg_limit", limits.get("parity_agg_limit"))
        p_agg_base = tol.get("parity_agg_baseline", limits.get("parity_agg_baseline"))
        p_agg_margin = limits.get("max_prefill_decode_parity_agg")
        p_doc = tol.get("parity_max_doc_abs_diff")
        p_doc_lim = tol.get("parity_max_doc_limit", limits.get("parity_max_doc_limit"))
        p_doc_base = tol.get("parity_max_doc_baseline", limits.get("parity_max_doc_baseline"))
        p_doc_margin = limits.get("max_prefill_decode_parity_doc")
        agg_rel = f" [base {_fmt_num(p_agg_base)}+{p_agg_margin}]" if p_agg_base is not None else ""
        doc_rel = f" [base {_fmt_num(p_doc_base)}+{p_doc_margin}]" if p_doc_base is not None else ""
        lines.append(
            f"  parity: agg={_fmt_num(p_agg)} (<={_fmt_num(p_agg_lim)}{agg_rel}) "
            f"doc={_fmt_num(p_doc)} (<={_fmt_num(p_doc_lim)}{doc_rel})"
        )
    elif tol.get("mean_kl_nats") is not None or tol.get("mean_delta_nll") is not None:
        lines.append(
            "  distribution: "
            f"kl={_fmt_num(tol.get('mean_kl_nats'))} (<={limits.get('max_kl_nats')}) "
            f"delta_nll={_fmt_num(tol.get('mean_delta_nll'), signed=True)} (<={limits.get('max_delta_nll')})"
        )
    elif tol.get("max_scaled_err") is not None:
        lines.append(
            f"  tolerance: max_scaled_err={_fmt_num(tol.get('max_scaled_err'))} (<={limits.get('max_scaled_err')})"
        )

    if out.get("error"):
        first_line = str(out["error"]).splitlines()[0][:180]
        lines.append(f"  error: {first_line}")
    return "\n".join(lines)


def format_board_summary(entries: list[dict[str, Any]]) -> str:
    """Compact one-line-per-entry board view with scores, gains, and failure reasons."""
    if not entries:
        return "(board empty)"
    lines = []
    for e in entries:
        eid = e.get("id", "?")
        name = e.get("name", "?")
        status = e.get("status", "?")
        tier = e.get("reload_tier", "fast")
        score = f"{float(e['score_ms']):.3f}ms" if e.get("score_ms") is not None else "-"
        gain = f"{float(e['gain_pct']):+.2f}%" if e.get("gain_pct") is not None else "-"
        timings = e.get("timings_ms") or {}
        t_str = (" [" + ", ".join(f"{k}={float(v):.2f}" for k, v in timings.items()) + "]") if timings else ""
        diag = []
        if e.get("decode_delta_nll") is not None:
            diag.append(f"dNLL={float(e['decode_delta_nll']):+.4f}")
        if e.get("max_doc_delta_nll") is not None:
            diag.append(f"max_doc={float(e['max_doc_delta_nll']):+.4f}")
        if e.get("parity_max_doc_abs_diff") is not None:
            plim = e.get("parity_max_doc_limit")
            p_part = f"p_doc={float(e['parity_max_doc_abs_diff']):.4f}"
            if plim is not None:
                p_part += f"/{float(plim):.4f}"
            diag.append(p_part)
        if e.get("failure_reasons"):
            diag.append("FAIL=" + "; ".join(str(r) for r in e["failure_reasons"]))
        elif e.get("error"):
            diag.append("ERR=" + str(e["error"]).splitlines()[0][:80])
        diag_str = (" | " + " ".join(diag)) if diag else ""
        lines.append(f"#{eid} {name} ({tier}) | {status} | {score}{t_str} ({gain}){diag_str}")
    return "\n".join(lines)


def _read_deploy_bundle(pkg_dir: Path) -> dict[str, str]:
    root = pkg_dir.expanduser().resolve()
    missing = [f for f in REQUIRED_FILES if not (root / f).is_file()]
    if missing:
        raise SystemExit(f"deploy package {root} is missing required files: {missing}")
    bundle = {f: (root / f).read_text() for f in REQUIRED_FILES}
    m = json.loads(bundle["manifest.json"])
    cs = m.get("corpus_splits")
    if isinstance(cs, dict):
        m["corpus_splits"] = {
            k: str((root / v).resolve()) if (not Path(v).is_absolute() and (root / v).is_file()) else v
            for k, v in cs.items()
        }
        bundle["manifest.json"] = json.dumps(m, indent=2) + "\n"
    return bundle


def build_daemon_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="amberd", description="Amber model-agnostic GPU serving & compiler daemon")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765, help="Agent control-plane HTTP port (default: 8765)")
    p.add_argument("--serve-port", type=int, default=8000, help="OpenAI serving-plane HTTP port (default: 8000)")
    p.add_argument(
        "--state-dir", type=Path, default=None, help="State/deployments/board directory (default: ~/.amber/state)"
    )
    p.add_argument(
        "--package", type=Path, default=None, help="Optional initial printed package directory to deploy on boot"
    )
    p.add_argument("--token", default=os.environ.get("AMBER_TOKEN"), help="Optional bearer token for control plane")
    p.add_argument(
        "--drift-threshold", type=float, default=0.20, help="L1/TV drift score threshold for needs_optimization"
    )
    p.add_argument("--min-drift-samples", type=int, default=5, help="Minimum requests before drift triggers")
    p.add_argument(
        "--require-base",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="require matching --base source_hash on every eval (default: on; pass --no-require-base to disable)",
    )
    p.add_argument(
        "--redact-heldout",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="redact per-doc heldout metrics in eval responses (default: on; pass --no-redact-heldout to disable)",
    )
    p.add_argument(
        "--serve-first",
        action="store_true",
        help="boot :8000 immediately after loading weights and defer S0 baseline/corpus prep until first eval or `amber prepare`",
    )
    p.add_argument(
        "--max-batch",
        type=int,
        default=None,
        help="max concurrent decode batch slots for the serving scheduler (default: manifest max_batch_size or 4)",
    )
    p.add_argument(
        "--prefix-cache-size",
        type=int,
        default=4,
        help="max multi-turn KV prefix cache entries (default: 4; 0 disables)",
    )
    return p


def main_daemon(argv=None) -> None:
    a = build_daemon_parser().parse_args(argv)
    daemon = AmberDaemon(
        host=a.host,
        control_port=a.port,
        serve_port=a.serve_port,
        state_dir=a.state_dir,
        token=a.token,
        initial_package=a.package,
        prepare_baseline=not a.serve_first,
        drift_threshold=a.drift_threshold,
        min_samples_for_drift=a.min_drift_samples,
        require_base_hash=a.require_base,
        redact_heldout=a.redact_heldout,
        max_batch_size=a.max_batch,
        prefix_cache_size=a.prefix_cache_size,
    )
    daemon.serve_forever()


def _run_chat_client(
    *,
    serve_url: str,
    system: str | None,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
    stream: bool,
    once_prompt: str | None = None,
) -> None:
    base = serve_url.rstrip("/")
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})

    def _send_turn(user_text: str) -> None:
        messages.append({"role": "user", "content": user_text})
        payload: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "stream": stream,
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}
        req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        chunks: list[str] = []
        usage: dict[str, Any] = {}
        metrics: dict[str, Any] = {}
        if stream:
            with urllib.request.urlopen(req, timeout=600) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    ev = json.loads(data_str)
                    if ev.get("usage"):
                        usage = ev["usage"]
                    if ev.get("amber_metrics"):
                        metrics = ev["amber_metrics"]
                    for ch in ev.get("choices") or []:
                        piece = (ch.get("delta") or {}).get("content") or ""
                        if piece:
                            chunks.append(piece)
                            sys.stdout.write(piece)
                            sys.stdout.flush()
            sys.stdout.write("\n")
            sys.stdout.flush()
            reply = "".join(chunks)
        else:
            with urllib.request.urlopen(req, timeout=600) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            reply = str((body["choices"][0].get("message") or {}).get("content") or "")
            usage = body.get("usage") or {}
            metrics = body.get("amber_metrics") or {}
            print(reply)
        elapsed = max(1e-6, time.perf_counter() - t0)
        messages.append({"role": "assistant", "content": reply})
        out_tok = int(usage.get("completion_tokens", 0))
        cached = int(
            metrics.get("cached_tokens") or (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        )
        ttft = metrics.get("ttft_ms")
        tpot = metrics.get("tpot_ms")
        tps = (1000.0 / float(tpot)) if (tpot and float(tpot) > 0) else (out_tok / elapsed if out_tok else 0.0)
        stats_parts = [f"{out_tok} tok", f"{tps:.1f} tok/s"]
        if ttft is not None:
            stats_parts.append(f"TTFT {float(ttft):.0f}ms")
        if cached:
            stats_parts.append(f"cached {cached} tok")
        sys.stderr.write(f"[{' | '.join(stats_parts)}]\n")
        sys.stderr.flush()

    if once_prompt is not None:
        _send_turn(once_prompt)
        return

    print(f"Connected to {base} (type /clear to reset, /quit to exit)")
    while True:
        try:
            user_text = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text:
            continue
        if user_text in ("/quit", "/exit"):
            break
        if user_text == "/clear":
            messages = [{"role": "system", "content": system}] if system else []
            print("(cleared conversation)")
            continue
        _send_turn(user_text)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="amber", description="Amber model-agnostic agent CLI")
    p.add_argument(
        "--url",
        default=os.environ.get("AMBER_URL", "http://127.0.0.1:8765"),
        help="amberd control URL (default: $AMBER_URL or http://127.0.0.1:8765)",
    )
    p.add_argument(
        "--token", default=os.environ.get("AMBER_TOKEN"), help="optional bearer token (default: $AMBER_TOKEN)"
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=float(os.environ.get("AMBER_TIMEOUT", "1800")),
        help="HTTP request timeout in seconds (default: $AMBER_TIMEOUT or 1800)",
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--url", default=argparse.SUPPRESS)
    common.add_argument("--token", default=argparse.SUPPRESS)
    common.add_argument("--timeout", type=float, default=argparse.SUPPRESS)

    sub = p.add_subparsers(dest="cmd", required=True)

    # Enthusiast one-command runner: `amber run <hf-model | local-pkg | github:owner/repo/path>`
    srun = sub.add_parser(
        "run",
        parents=[common],
        help="instant serve-first boot for a HuggingFace model, local Amber package, or shared github:/https: engine",
    )
    srun.add_argument("spec", help="HuggingFace model ID, local package/checkpoint dir, or github:/https: engine URL")
    srun.add_argument("--host", default="127.0.0.1")
    srun.add_argument("--port", type=int, default=8000, help="OpenAI serving HTTP port (default: 8000)")
    srun.add_argument("--control-port", type=int, default=8765, help="Agent control-plane HTTP port (default: 8765)")
    srun.add_argument("--quant", choices=["none", "w4a16", "w8a16"], default="none")
    srun.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    srun.add_argument("--max-batch", type=int, default=4, help="max concurrent decode slots (default: 4)")
    srun.add_argument("--prefix-cache-size", type=int, default=4)
    srun.add_argument("--state-dir", type=Path, default=None)
    srun.add_argument("--cache-dir", type=Path, default=None)
    srun.add_argument("--prepare", action="store_true", help="run S0 baseline/corpus prep synchronously before serving")
    srun.add_argument(
        "--build-corpus",
        action="store_true",
        help="auto-build multi-domain calibration corpus when scaffolding an HF starter package",
    )
    srun.add_argument("--drift-threshold", type=float, default=0.20)
    srun.add_argument("--min-drift-samples", type=int, default=5)
    srun.add_argument("--require-base", action=argparse.BooleanOptionalAction, default=True)
    srun.add_argument("--redact-heldout", action=argparse.BooleanOptionalAction, default=True)

    # Convenience alias: `amber serve` launches amberd directly (optionally resolving a positional spec)
    ss = sub.add_parser("serve", parents=[common], help="start amberd (control + serving daemon)")
    ss.add_argument("spec", nargs="?", default=None, help="optional model ID, package dir, or engine URL")
    ss.add_argument("--host", default="127.0.0.1")
    ss.add_argument("--port", type=int, default=8765)
    ss.add_argument("--serve-port", type=int, default=8000)
    ss.add_argument("--state-dir", type=Path, default=None)
    ss.add_argument("--package", type=Path, default=None)
    ss.add_argument("--quant", choices=["none", "w4a16", "w8a16"], default="none")
    ss.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    ss.add_argument("--serve-first", action="store_true", help="open :8000 immediately and defer baseline prep")
    ss.add_argument("--max-batch", type=int, default=None)
    ss.add_argument("--prefix-cache-size", type=int, default=4)
    ss.add_argument("--drift-threshold", type=float, default=0.20)
    ss.add_argument("--min-drift-samples", type=int, default=5)
    ss.add_argument("--require-base", action=argparse.BooleanOptionalAction, default=True)
    ss.add_argument("--redact-heldout", action=argparse.BooleanOptionalAction, default=True)

    # Scaffold a 4-file editable HF starter package without starting the daemon
    sinit = sub.add_parser("init", parents=[common], help="scaffold a 4-file Amber package from a HuggingFace model")
    sinit.add_argument("model", help="HuggingFace model ID or local checkpoint directory")
    sinit.add_argument("-o", "--out-dir", type=Path, required=True, help="output package directory")
    sinit.add_argument("--quant", choices=["none", "w4a16", "w8a16"], default="none")
    sinit.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    sinit.add_argument("--max-batch", type=int, default=4)
    sinit.add_argument("--build-corpus", action="store_true", help="also generate auto multi-domain corpus splits")

    # Interactive terminal chat client talking to the OpenAI Serving Plane (:8000)
    schat = sub.add_parser("chat", parents=[common], help="interactive streaming chat client for amberd :8000")
    schat.add_argument(
        "--serve-url",
        default=os.environ.get("AMBER_SERVE_URL", "http://127.0.0.1:8000"),
        help="OpenAI serving plane URL (default: $AMBER_SERVE_URL or http://127.0.0.1:8000)",
    )
    schat.add_argument("--system", default=None, help="optional system prompt")
    schat.add_argument("--prompt", default=None, help="single-turn non-interactive prompt")
    schat.add_argument("--max-tokens", type=int, default=512)
    schat.add_argument("--temperature", type=float, default=0.7)
    schat.add_argument("--top-p", type=float, default=0.9)
    schat.add_argument("--top-k", type=int, default=0)
    schat.add_argument("--min-p", type=float, default=0.0)
    schat.add_argument("--no-stream", action="store_true", help="disable SSE streaming")

    sub.add_parser("prepare", parents=[common], help="run S0 baseline and corpus-NLL prep on a serve-first daemon")

    sub.add_parser("info", parents=[common], help="inspect GPU, environment, active deployment, and drift summary")
    sub.add_parser("status", parents=[common], help="detailed engine, baseline, incumbent, and stack status")

    st = sub.add_parser(
        "telemetry", parents=[common], help="inspect live serving traffic histogram, latency, and drift"
    )
    st.add_argument("--window", type=float, default=None, help="lookback window in seconds (default: 3600)")

    sd = sub.add_parser("deploy", parents=[common], help="deploy an agent-printed model package onto amberd")
    sd.add_argument(
        "package_dir",
        type=Path,
        help="local package directory containing manifest.json, loader.py, model.py, kernels.py",
    )
    sd.add_argument("--regime", default=None, help="optional initial regime name from manifest.json")
    sd.add_argument(
        "--remote-path",
        action="store_true",
        help="treat package_dir as a path already on the amberd host instead of uploading files",
    )
    sd.add_argument(
        "--serve-first",
        action="store_true",
        help="open :8000 immediately after weight load and defer S0 baseline/corpus prep",
    )

    stg = sub.add_parser(
        "target", parents=[common], help="set active optimization target from telemetry or explicit workload"
    )
    stg.add_argument(
        "--from-telemetry", action="store_true", help="lock target weights to live serving traffic histogram"
    )
    stg.add_argument("--regime", default=None, help="select a named regime from manifest.json")
    stg.add_argument("--shapes", default=None, help="explicit shape weights, e.g. 4096x16:0.8,512x16:0.2")
    stg.add_argument(
        "--workload",
        type=Path,
        default=None,
        help='JSON file with {"weights": {"CTXxBATCH": weight, ...}, "name"?: "..."}',
    )
    stg.add_argument("--name", default=None, help="optional name for this target")

    sp = sub.add_parser("profile", parents=[common], help="CUDA kernel profile of active incumbent")
    sp.add_argument("--key", default=None, help="shape key, e.g. 1024x4 (default: last key)")
    sp.add_argument("key_pos", nargs="?", default=None, help="same as --key")
    sp.add_argument("--top", type=int, default=10)

    sb = sub.add_parser("board", parents=[common], help="recent evaluation log")
    sb.add_argument("--limit", type=int, default=20)
    sb.add_argument(
        "--summary", action="store_true", help="print compact one-line-per-eval summary table instead of JSON"
    )

    spull = sub.add_parser(
        "pull", parents=[common], help="download current winning package files & source_hash to a local directory"
    )
    spull.add_argument("out_dir", type=Path)

    snotes = sub.add_parser("notes", parents=[common], help="read shared multi-agent collaboration board messages")
    snotes.add_argument("--limit", type=int, default=30)
    snotes.add_argument("--kind", choices=["note", "claim", "finding", "handoff"], default=None)

    spost = sub.add_parser(
        "post", parents=[common], help="post a claim, finding, handoff, or note to the shared multi-agent board"
    )
    spost.add_argument("message", help="message text for peer agents")
    spost.add_argument("--agent", default="byoa")
    spost.add_argument("--kind", choices=["note", "claim", "finding", "handoff"], default="note")
    spost.add_argument("--tags", default="", help="comma-separated tags, e.g. gdn,loader")

    se = sub.add_parser("eval", parents=[common], help="evaluate candidate package edits or patch file")
    se.add_argument("patch", nargs="?", type=Path, default=None, help="python file defining apply(ctx) -> restore_fn")
    se.add_argument(
        "--files",
        nargs="+",
        type=Path,
        default=None,
        help="printed-package files to update (loader.py, model.py, kernels.py)",
    )
    se.add_argument("--name", required=True)
    se.add_argument("--hypothesis", default="")
    se.add_argument("--agent", default="byoa")
    se.add_argument(
        "--base",
        default=None,
        help="expected source_hash (auto-read from .amber_base if present; prevents clobbering peer wins)",
    )
    se.add_argument(
        "--mode",
        choices=["tolerant", "incremental", "strict"],
        default="tolerant",
        help="tolerant (default: mean KL / delta-NLL); incremental (tolerant + exact vs incumbent); strict (bit-exact)",
    )
    se.add_argument("--no-commit", action="store_true")
    se.add_argument("--profile", nargs="?", const="last", default=None, help="include per-kernel before/after diff")
    se.add_argument("--replaces", default=None, help="name of a committed patch this candidate supersedes")
    se.add_argument(
        "--summary", action="store_true", help="print only the compact verdict summary to stdout (omits full JSON)"
    )

    sr = sub.add_parser("revert", parents=[common], help="remove one committed patch from staging stack")
    sr.add_argument("name")

    sub.add_parser("reset-board", parents=[common], help="clear board and reset staging stack to deployed baseline")
    sub.add_parser("promote", parents=[common], help="atomically promote winning stack to live serving and reset drift")
    sub.add_parser("rollback", parents=[common], help="roll back live serving to previous promoted revision")
    sub.add_parser("restart", parents=[common], help="cleanly reset GPU runtime and replay committed stack")

    sv = sub.add_parser(
        "verify-bench", parents=[common], help="run an outer benchmark command against live serving plane"
    )
    sv.add_argument(
        "--cmd", dest="bench_cmd", required=True, help="shell command run on amberd host with AMBER_SERVE_URL set"
    )
    sv.add_argument("--bench-timeout", dest="bench_timeout", type=int, default=None)

    sm = sub.add_parser("emit", parents=[common], help="export winning printed package to standalone directory")
    sm.add_argument("out_dir", type=Path)

    sub.add_parser("stop", parents=[common], help="shut down amberd cleanly")
    return p


def main(argv=None) -> None:
    p = build_parser()
    a = p.parse_args(argv)

    if a.cmd == "init":
        pkg_dir = scaffold_hf_package(
            a.model,
            a.out_dir,
            quant=a.quant,
            dtype=a.dtype,
            max_batch_size=a.max_batch,
            build_corpus=a.build_corpus,
        )
        print(json.dumps({"scaffolded": str(pkg_dir), "model": a.model, "quant": a.quant, "dtype": a.dtype}, indent=2))
        return

    if a.cmd == "chat":
        _run_chat_client(
            serve_url=a.serve_url,
            system=a.system,
            max_tokens=a.max_tokens,
            temperature=a.temperature,
            top_p=a.top_p,
            top_k=a.top_k,
            min_p=a.min_p,
            stream=not a.no_stream,
            once_prompt=a.prompt,
        )
        return

    if a.cmd == "run":
        resolved = resolve_package_spec(
            a.spec,
            cache_dir=a.cache_dir,
            quant=a.quant,
            dtype=a.dtype,
            max_batch_size=a.max_batch,
            build_corpus=a.build_corpus,
        )
        sys.stderr.write(
            f"[amber] resolved {resolved['kind']} -> {resolved['package_dir']} (serve-first={not a.prepare})\n"
        )
        sys.stderr.flush()
        daemon = AmberDaemon(
            host=a.host,
            control_port=a.control_port,
            serve_port=a.port,
            state_dir=a.state_dir,
            token=a.token,
            initial_package=resolved["package_dir"],
            prepare_baseline=bool(a.prepare),
            drift_threshold=a.drift_threshold,
            min_samples_for_drift=a.min_drift_samples,
            require_base_hash=a.require_base,
            redact_heldout=a.redact_heldout,
            max_batch_size=a.max_batch,
            prefix_cache_size=a.prefix_cache_size,
        )
        daemon.serve_forever()
        return

    if a.cmd == "serve":
        pkg = a.package
        if pkg is None and a.spec is not None:
            resolved = resolve_package_spec(
                a.spec,
                quant=a.quant,
                dtype=a.dtype,
                max_batch_size=a.max_batch or 4,
            )
            pkg = Path(resolved["package_dir"])
        daemon = AmberDaemon(
            host=a.host,
            control_port=a.port,
            serve_port=a.serve_port,
            state_dir=a.state_dir,
            token=a.token,
            initial_package=pkg,
            prepare_baseline=not a.serve_first,
            drift_threshold=a.drift_threshold,
            min_samples_for_drift=a.min_drift_samples,
            require_base_hash=a.require_base,
            redact_heldout=a.redact_heldout,
            max_batch_size=a.max_batch,
            prefix_cache_size=a.prefix_cache_size,
        )
        daemon.serve_forever()
        return

    client_timeout = float(a.timeout)
    bench_timeout = int(a.bench_timeout) if getattr(a, "bench_timeout", None) is not None else int(client_timeout)
    if a.cmd == "verify-bench":
        client_timeout = max(client_timeout, float(bench_timeout) + 60.0)
    c = DaemonClient(a.url, token=a.token, timeout=client_timeout)
    if a.cmd == "info":
        out: Any = c.info()
    elif a.cmd == "status":
        out = c.status()
    elif a.cmd == "prepare":
        out = c.prepare()
    elif a.cmd == "telemetry":
        out = c.telemetry(window=a.window)
    elif a.cmd == "deploy":
        if a.remote_path:
            out = c.deploy(package_dir=str(a.package_dir), regime=a.regime, prepare_baseline=not a.serve_first)
        else:
            out = c.deploy(
                files=_read_deploy_bundle(a.package_dir), regime=a.regime, prepare_baseline=not a.serve_first
            )
    elif a.cmd == "target":
        if a.workload is not None:
            blob = json.loads(a.workload.read_text())
            out = c.set_target(weights=blob["weights"], name=a.name or blob.get("name"))
        elif a.shapes is not None:
            out = c.set_target(weights=_parse_shapes(a.shapes), name=a.name)
        elif a.regime is not None:
            out = c.set_target(regime=a.regime)
        elif a.from_telemetry:
            out = c.set_target(from_telemetry=True, name=a.name)
        else:
            raise SystemExit("target requires one of --from-telemetry, --regime, --shapes, or --workload")
    elif a.cmd == "profile":
        out = c.profile(key=a.key or a.key_pos, top=a.top)
    elif a.cmd == "board":
        out = c.board_entries(limit=a.limit)
    elif a.cmd == "pull":
        src = c.get_source()
        dst = a.out_dir.expanduser().resolve()
        dst.mkdir(parents=True, exist_ok=True)
        for fname, content in src["files"].items():
            (dst / fname).write_text(content)
        if src.get("source_hash"):
            (dst / ".amber_base").write_text(str(src["source_hash"]) + "\n")
        out = {
            "pulled_to": str(dst),
            "source_hash": src.get("source_hash"),
            "incumbent_ms": src.get("incumbent_ms"),
            "committed": src.get("committed", []),
            "files": sorted(src["files"].keys()),
        }
    elif a.cmd == "notes":
        out = c.list_notes(limit=a.limit, kind=a.kind)
    elif a.cmd == "post":
        tags = [t.strip() for t in a.tags.split(",") if t.strip()]
        out = c.post_note(a.message, agent=a.agent, kind=a.kind, tags=tags)
    elif a.cmd == "revert":
        out = c.revert(a.name)
    elif a.cmd == "reset-board":
        out = c.reset_board()
    elif a.cmd == "promote":
        out = c.promote()
    elif a.cmd == "rollback":
        out = c.rollback()
    elif a.cmd == "restart":
        out = c.restart()
    elif a.cmd == "verify-bench":
        out = c.verify_bench(a.bench_cmd, timeout_seconds=bench_timeout)
    elif a.cmd == "emit":
        out = c.emit(str(a.out_dir))
    elif a.cmd == "stop":
        out = c.shutdown()
    else:
        source = _load_eval_source(a.patch, a.files)
        base_hash = a.base
        if base_hash is None and a.files:
            for fp in a.files:
                bf = fp.parent / ".amber_base"
                if bf.is_file():
                    base_hash = bf.read_text().strip() or None
                    if base_hash:
                        break
        out = c.evaluate(
            a.name,
            source,
            mode=a.mode,
            commit=not a.no_commit,
            agent_id=a.agent,
            hypothesis=a.hypothesis,
            replaces=a.replaces,
            profile=a.profile,
            base_hash=base_hash,
        )
        if out.get("committed") and out.get("source_hash") and a.files:
            bf = a.files[0].parent / ".amber_base"
            if bf.is_file():
                bf.write_text(str(out["source_hash"]) + "\n")
    if a.cmd == "board" and a.summary:
        assert isinstance(out, list)
        print(format_board_summary(out))
        return
    if a.cmd == "eval":
        assert isinstance(out, dict)
        summary_txt = format_eval_summary(out)
        if a.summary:
            print(summary_txt)
        else:
            print(json.dumps(out, indent=2))
            sys.stderr.write(summary_txt + "\n")
            sys.stderr.flush()
        if out.get("status") not in ("accepted", "verified_not_committed"):
            sys.exit(2)
        return
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
