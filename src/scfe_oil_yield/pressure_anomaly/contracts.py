"""Contracts for separator surge quarantine and vessel revision arbitration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AnomalyPolicy:
    """Thresholds governing outlier vessel attenuation, quarantine, and staleness."""

    attenuate_threshold: float = 2.5
    quarantine_threshold: float = 5.0
    min_attenuated_weight: float = 0.15
    pressure_weight: float = 0.65
    temp_weight: float = 0.35
    min_calibration_epoch: int = 1


@dataclass(frozen=True)
class VesselAnomalyVerdict:
    """Per-kettle surge verdict and bounded trust weight."""

    vessel_id: str
    status: str
    robust_deviation: float
    raw_surge_score: float
    normalized_trust_weight: float
    attenuation_factor: float
    max_revision: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "vessel_id": self.vessel_id,
            "status": self.status,
            "robust_deviation": self.robust_deviation,
            "raw_surge_score": self.raw_surge_score,
            "normalized_trust_weight": self.normalized_trust_weight,
            "attenuation_factor": self.attenuation_factor,
            "max_revision": self.max_revision,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class AnomalyArbitrationReport:
    """Fleet arbitration result mapping each kettle to an attenuation factor."""

    active_generation: int
    min_calibration_epoch: int
    verdicts: tuple[VesselAnomalyVerdict, ...]
    attenuation_by_vessel: dict[str, float]
    quarantined_vessels: tuple[str, ...]
    rejected_stale_vessels: tuple[str, ...]
    trust_weight_sum: float
