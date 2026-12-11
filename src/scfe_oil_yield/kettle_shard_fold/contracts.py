"""Typed contracts for exact canonical extractor kettle bucket folding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class KettleBucket:
    """Exact Decimal-backed yield reduction bucket for one extractor kettle."""

    vessel_id: str
    sample_count: int
    weighted_yield_sum_str: str
    feedstock_weight_sum_str: str
    mean_yield_pct: float
    canonical_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "vessel_id": self.vessel_id,
            "sample_count": self.sample_count,
            "weighted_yield_sum_str": self.weighted_yield_sum_str,
            "feedstock_weight_sum_str": self.feedstock_weight_sum_str,
            "mean_yield_pct": self.mean_yield_pct,
            "canonical_digest": self.canonical_digest,
        }


@dataclass(frozen=True)
class FoldedYieldReport:
    """Fleet-wide folded essential oil yield summary invariant to topology."""

    total_sample_count: int
    total_weighted_yield_str: str
    total_feedstock_weight_str: str
    fleet_mean_yield_pct: float
    per_kettle_buckets: tuple[KettleBucket, ...]
    active_sample_ids: tuple[str, ...]
    state_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_sample_count": self.total_sample_count,
            "total_weighted_yield_str": self.total_weighted_yield_str,
            "total_feedstock_weight_str": self.total_feedstock_weight_str,
            "fleet_mean_yield_pct": self.fleet_mean_yield_pct,
            "per_kettle_buckets": [b.to_dict() for b in self.per_kettle_buckets],
            "active_sample_ids": list(self.active_sample_ids),
            "state_digest": self.state_digest,
        }
