"""Typed contracts for SQLite WAL extraction epoch ledger and rollback auditing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EpochCheckpoint:
    """Snapshot of a committed extraction epoch and its generation fence."""

    epoch_id: int
    generation: int
    status: str
    active_yield_sum_str: str
    active_weight_sum_str: str
    active_sample_count: int
    gradient_norm: float
    state_digest: str
    created_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_id": self.epoch_id,
            "generation": self.generation,
            "status": self.status,
            "active_yield_sum_str": self.active_yield_sum_str,
            "active_weight_sum_str": self.active_weight_sum_str,
            "active_sample_count": self.active_sample_count,
            "gradient_norm": self.gradient_norm,
            "state_digest": self.state_digest,
            "created_at_ms": self.created_at_ms,
        }


@dataclass(frozen=True)
class VesselCommitRecord:
    """Individual extractor vessel shard commit recorded under an epoch."""

    commit_id: int
    idempotency_key: str
    epoch_id: int
    generation: int
    vessel_id: str
    sample_count: int
    yield_delta_str: str
    weight_delta_str: str
    retracted: bool
    created_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "commit_id": self.commit_id,
            "idempotency_key": self.idempotency_key,
            "epoch_id": self.epoch_id,
            "generation": self.generation,
            "vessel_id": self.vessel_id,
            "sample_count": self.sample_count,
            "yield_delta_str": self.yield_delta_str,
            "weight_delta_str": self.weight_delta_str,
            "retracted": self.retracted,
            "created_at_ms": self.created_at_ms,
        }


@dataclass(frozen=True)
class RetractionAuditRecord:
    """Audit record emitted upon late-vessel retraction or epoch rollback."""

    retraction_id: int
    commit_id: int
    vessel_id: str
    previous_epoch: int
    new_epoch: int
    new_generation: int
    reason: str
    retracted_yield_str: str
    retracted_weight_str: str
    created_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "retraction_id": self.retraction_id,
            "commit_id": self.commit_id,
            "vessel_id": self.vessel_id,
            "previous_epoch": self.previous_epoch,
            "new_epoch": self.new_epoch,
            "new_generation": self.new_generation,
            "reason": self.reason,
            "retracted_yield_str": self.retracted_yield_str,
            "retracted_weight_str": self.retracted_weight_str,
            "created_at_ms": self.created_at_ms,
        }


@dataclass(frozen=True)
class CommitResult:
    """Outcome of an optimistic BEGIN IMMEDIATE vessel commit."""

    accepted: bool
    idempotent_replay: bool
    epoch_id: int
    generation: int
    commit_id: int | None
    conflict_reason: str = ""


@dataclass(frozen=True)
class RollbackResult:
    """Outcome of rolling back committed extraction epochs to an earlier point."""

    previous_epoch: int
    target_epoch: int
    new_generation: int
    invalidated_commits: int
    restored_yield_sum_str: str
    restored_weight_sum_str: str
    restored_sample_count: int


@dataclass(frozen=True)
class StagedBatchRecord:
    """Open multi-shard reporting batch whose pieces have not yet been booked."""

    batch_id: str
    window_cutoff_ms: int
    created_at_ms: int
    updated_at_ms: int
    staged_count: int


@dataclass(frozen=True)
class StagedReadingRecord:
    """Canonical latest-revision reading held inside an open staged batch."""

    batch_id: str
    sample_id: str
    vessel_id: str
    sample_ts_ms: int
    revision: int
    payload_json: str


@dataclass(frozen=True)
class ReceiptRecord:
    """Persisted terminal response for an idempotency key, replayed verbatim."""

    idempotency_key: str
    kind: str
    batch_id: str
    status_code: int
    response_json: str
    created_at_ms: int


@dataclass(frozen=True)
class ModelStateRecord:
    """Persisted terpene model weights and step index for crash-safe replay."""

    generation: int
    step_index: int
    weights_json: str
    updated_at_ms: int
