"""Live serving traffic telemetry, workload bucketing, and drift detection for Amber.

Records every request served on the Serving Plane into a bounded thread-safe ring buffer, buckets requests into
shape keys `(ctx_bucket, batch_bucket)` matching the active deployment's keys (or canonical buckets), and computes
Total Variation (L1/2) drift against the target distribution the engine was last optimized for.

This enables both autonomous user workflows:
  1. "Check Amber every hour and see if the engine needs optimization" -> `amber telemetry` + `drift_score`
  2. "We have to process Y batching data, optimize the engine for that" -> `amber target --shapes ...`
"""

from __future__ import annotations

import math
import statistics
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class RequestSample:
    ts: float
    prompt_tokens: int
    output_tokens: int
    concurrency: int
    ttft_ms: float
    tpot_ms: float
    prefix_hit_rate: float = 0.0


def _nearest_key(prompt_tokens: int, concurrency: int, keys: list[tuple[int, int]]) -> str:
    """Map an observed `(prompt_tokens, concurrency)` onto the nearest deployed shape key `CTXxBATCH`."""
    c_obs = max(1, int(prompt_tokens))
    b_obs = max(1, int(concurrency))
    if not keys:
        ctx_b = min((128, 256, 1024, 4096, 16384), key=lambda c: abs(math.log2(c_obs / c)))
        bat_b = min((1, 4, 8, 16, 32), key=lambda b: abs(math.log2(b_obs / b)))
        return f"{ctx_b}x{bat_b}"
    best = min(
        keys,
        key=lambda kb: abs(math.log2(c_obs / max(1, kb[0]))) + 1.5 * abs(math.log2(b_obs / max(1, kb[1]))),
    )
    return f"{best[0]}x{best[1]}"


def _normalize(weights: dict[str, float]) -> dict[str, float]:
    total = sum(max(0.0, float(v)) for v in weights.values())
    if total <= 0.0:
        return {}
    return {str(k): round(max(0.0, float(v)) / total, 4) for k, v in weights.items() if float(v) > 0.0}


def total_variation_distance(a: dict[str, float], b: dict[str, float]) -> float:
    """TV distance in [0.0, 1.0]: 0.0 = identical traffic distributions, 1.0 = completely disjoint."""
    na, nb = _normalize(a), _normalize(b)
    if not na or not nb:
        return 0.0
    keys = set(na) | set(nb)
    return round(0.5 * sum(abs(na.get(k, 0.0) - nb.get(k, 0.0)) for k in keys), 4)


def _percentile(vals: list[float], pct: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, round((pct / 100.0) * (len(s) - 1))))
    return round(s[idx], 3)


class TelemetryCollector:
    """Thread-safe rolling telemetry collector and drift detector."""

    def __init__(
        self,
        *,
        max_samples: int = 2000,
        window_seconds: float = 3600.0,
        drift_threshold: float = 0.20,
        min_samples_for_drift: int = 5,
    ):
        self._lock = threading.Lock()
        self._samples: deque[RequestSample] = deque(maxlen=max_samples)
        self.window_seconds = window_seconds
        self.drift_threshold = drift_threshold
        self.min_samples_for_drift = min_samples_for_drift
        self._keys: list[tuple[int, int]] = []
        self._optimized_target: dict[str, float] = {}
        self._optimized_target_name: str = "uniform"
        self._optimized_at: float | None = None
        self._total_requests: int = 0
        self._total_prompt_tokens: int = 0
        self._total_output_tokens: int = 0

    def configure_keys(self, keys: list[tuple[int, int]], *, initial_target: dict[str, float] | None = None) -> None:
        with self._lock:
            self._keys = [(int(k[0]), int(k[1])) for k in keys]
            if initial_target:
                self._optimized_target = _normalize(initial_target)
            elif self._keys:
                u = 1.0 / len(self._keys)
                self._optimized_target = _normalize({f"{c}x{b}": u for c, b in self._keys})
            self._optimized_target_name = "uniform"
            self._optimized_at = time.time()

    def mark_promoted(self, target_weights: dict[str, float], *, name: str = "custom") -> None:
        """Record the distribution the newly promoted engine was optimized for (resets drift baseline)."""
        with self._lock:
            self._optimized_target = _normalize(target_weights)
            self._optimized_target_name = name
            self._optimized_at = time.time()

    def record(
        self,
        *,
        prompt_tokens: int,
        output_tokens: int,
        concurrency: int,
        ttft_ms: float,
        tpot_ms: float,
        prefix_hit_rate: float = 0.0,
        ts: float | None = None,
    ) -> None:
        now = time.time() if ts is None else float(ts)
        with self._lock:
            self._samples.append(
                RequestSample(
                    ts=now,
                    prompt_tokens=int(prompt_tokens),
                    output_tokens=int(output_tokens),
                    concurrency=max(1, int(concurrency)),
                    ttft_ms=float(ttft_ms),
                    tpot_ms=float(tpot_ms),
                    prefix_hit_rate=float(prefix_hit_rate),
                )
            )
            self._total_requests += 1
            self._total_prompt_tokens += int(prompt_tokens)
            self._total_output_tokens += int(output_tokens)

    def clear_window(self) -> None:
        with self._lock:
            self._samples.clear()

    def snapshot(self, *, window_seconds: float | None = None) -> dict[str, Any]:
        win = self.window_seconds if window_seconds is None else float(window_seconds)
        cutoff = time.time() - win
        with self._lock:
            recent = [s for s in self._samples if s.ts >= cutoff]
            counts: Counter[str] = Counter()
            ttfts, tpots, prompts, outputs, concs = [], [], [], [], []
            for s in recent:
                counts[_nearest_key(s.prompt_tokens, s.concurrency, self._keys)] += 1
                ttfts.append(s.ttft_ms)
                tpots.append(s.tpot_ms)
                prompts.append(s.prompt_tokens)
                outputs.append(s.output_tokens)
                concs.append(s.concurrency)
            live_dist = _normalize({k: float(v) for k, v in counts.items()})
            drift = (
                total_variation_distance(live_dist, self._optimized_target)
                if len(recent) >= self.min_samples_for_drift
                else 0.0
            )
            needs_opt = bool(len(recent) >= self.min_samples_for_drift and drift >= self.drift_threshold)
            return {
                "window_seconds": win,
                "recent_requests": len(recent),
                "total_requests": self._total_requests,
                "total_prompt_tokens": self._total_prompt_tokens,
                "total_output_tokens": self._total_output_tokens,
                "live_distribution": live_dist,
                "optimized_target": dict(self._optimized_target),
                "optimized_target_name": self._optimized_target_name,
                "optimized_at": self._optimized_at,
                "drift_score": drift,
                "drift_threshold": self.drift_threshold,
                "needs_optimization": needs_opt,
                "latency": {
                    "ttft_p50_ms": _percentile(ttfts, 50),
                    "ttft_p95_ms": _percentile(ttfts, 95),
                    "tpot_p50_ms": _percentile(tpots, 50),
                    "tpot_p95_ms": _percentile(tpots, 95),
                },
                "traffic_summary": {
                    "mean_prompt_tokens": round(statistics.mean(prompts), 1) if prompts else None,
                    "mean_output_tokens": round(statistics.mean(outputs), 1) if outputs else None,
                    "mean_concurrency": round(statistics.mean(concs), 2) if concs else None,
                },
            }
