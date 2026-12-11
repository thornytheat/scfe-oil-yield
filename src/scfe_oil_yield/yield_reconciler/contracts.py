"""Contracts for multi-topology yield parity verification and memory benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TopologyOutcome:
    """Folded yield and gradient step output for one execution topology."""

    topology_name: str
    sample_count: int
    weighted_yield_sum_str: str
    feedstock_weight_sum_str: str
    fleet_mean_yield_pct: float
    state_digest: str
    updated_weights: tuple[float, float, float, float]
    clipped_grad_norm: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "topology_name": self.topology_name,
            "sample_count": self.sample_count,
            "weighted_yield_sum_str": self.weighted_yield_sum_str,
            "feedstock_weight_sum_str": self.feedstock_weight_sum_str,
            "fleet_mean_yield_pct": self.fleet_mean_yield_pct,
            "state_digest": self.state_digest,
            "updated_weights": list(self.updated_weights),
            "clipped_grad_norm": self.clipped_grad_norm,
        }


@dataclass(frozen=True)
class ParityVerificationReport:
    """Comparison summary proving exact invariance across execution topologies."""

    all_match: bool
    baseline_topology: str
    topologies: tuple[TopologyOutcome, ...]
    max_yield_abs_diff: float
    max_weight_abs_diff: float
    mismatched_topologies: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_match": self.all_match,
            "baseline_topology": self.baseline_topology,
            "topologies": [t.to_dict() for t in self.topologies],
            "max_yield_abs_diff": self.max_yield_abs_diff,
            "max_weight_abs_diff": self.max_weight_abs_diff,
            "mismatched_topologies": list(self.mismatched_topologies),
        }


@dataclass(frozen=True)
class MemoryBenchmarkResult:
    """Throughput, latency, and tracemalloc peak memory metrics."""

    items: int
    batches: int
    throughput_items_per_sec: float
    p95_ms: float
    peak_memory_kb: float
    memory_per_item_bytes: float
    bounded_linear_memory: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": self.items,
            "batches": self.batches,
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_ms": round(self.p95_ms, 4),
            "peak_memory_kb": round(self.peak_memory_kb, 2),
            "memory_per_item_bytes": round(self.memory_per_item_bytes, 2),
            "bounded_linear_memory": self.bounded_linear_memory,
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """End-to-end fault replay verification covering parity, retraction, and rollback."""

    parity_passed: bool
    stale_epoch_blocked: bool
    late_retraction_exact: bool
    rollback_isolated_accumulator: bool
    idempotent_replay_verified: bool
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "parity_passed": self.parity_passed,
            "stale_epoch_blocked": self.stale_epoch_blocked,
            "late_retraction_exact": self.late_retraction_exact,
            "rollback_isolated_accumulator": self.rollback_isolated_accumulator,
            "idempotent_replay_verified": self.idempotent_replay_verified,
            "details": self.details,
        }
