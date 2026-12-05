"""Traffic regimes: weights over workload shape keys, used to score candidates for the live traffic mix."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def key_str(key: tuple) -> str:
    return "x".join(str(k) for k in key)


@dataclass(frozen=True)
class TrafficRegime:
    name: str
    weights: dict  # shape key (tuple) -> weight

    def expected_ms(self, timings: list[dict[str, Any]]) -> float:
        by_key = {t["key"]: float(t["median_ms"]) for t in timings}
        total = sum(self.weights.values())
        return round(sum(w * by_key[key_str(k)] for k, w in self.weights.items()) / max(total, 1e-9), 4)

    def l1_distance(self, other: "TrafficRegime") -> float:
        keys = set(self.weights) | set(other.weights)
        return round(0.5 * sum(abs(self.weights.get(k, 0.0) - other.weights.get(k, 0.0)) for k in keys), 4)
