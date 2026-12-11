"""Typed contracts for extractor vessel telemetry ingestion and slicing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class VesselReading:
    """Single telemetry reading emitted by a supercritical CO2 extractor vessel."""

    sample_id: str
    vessel_id: str
    sample_ts_ms: int
    co2_density_kg_m3: float
    pressure_mpa: float
    separator_temp_k: float
    flow_kg_min: float
    oil_yield_pct: float
    feedstock_kg: float
    is_purge: bool = False
    is_padding: bool = False
    active: bool = True
    calibration_epoch: int = 1
    revision: int = 1

    def canonical_key(self) -> tuple[str, int, str]:
        """Deterministic sorting key invariant to network arrival order."""
        return (self.vessel_id, self.sample_ts_ms, self.sample_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "vessel_id": self.vessel_id,
            "sample_ts_ms": self.sample_ts_ms,
            "co2_density_kg_m3": self.co2_density_kg_m3,
            "pressure_mpa": self.pressure_mpa,
            "separator_temp_k": self.separator_temp_k,
            "flow_kg_min": self.flow_kg_min,
            "oil_yield_pct": self.oil_yield_pct,
            "feedstock_kg": self.feedstock_kg,
            "is_purge": self.is_purge,
            "is_padding": self.is_padding,
            "active": self.active,
            "calibration_epoch": self.calibration_epoch,
            "revision": self.revision,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> VesselReading:
        return cls(
            sample_id=str(payload["sample_id"]),
            vessel_id=str(payload["vessel_id"]),
            sample_ts_ms=int(payload["sample_ts_ms"]),
            co2_density_kg_m3=float(payload["co2_density_kg_m3"]),
            pressure_mpa=float(payload["pressure_mpa"]),
            separator_temp_k=float(payload["separator_temp_k"]),
            flow_kg_min=float(payload["flow_kg_min"]),
            oil_yield_pct=float(payload["oil_yield_pct"]),
            feedstock_kg=float(payload["feedstock_kg"]),
            is_purge=bool(payload.get("is_purge", False)),
            is_padding=bool(payload.get("is_padding", False)),
            active=bool(payload.get("active", True)),
            calibration_epoch=int(payload.get("calibration_epoch", 1)),
            revision=int(payload.get("revision", 1)),
        )


@dataclass(frozen=True)
class ExtractionSliceConfig:
    """Window cutoff and micro slicing configuration for vessel telemetry."""

    window_cutoff_ms: int
    window_start_ms: int | None = None
    micro_slice_size: int = 4
    strict_finite: bool = True


@dataclass(frozen=True)
class MaskedReadingSlot:
    """Audit wrapper capturing why a telemetry slot received zero weight."""

    reading: VesselReading
    mask_weight: float
    mask_reason: str


@dataclass(frozen=True)
class FeedSliceSummary:
    """Telemetry slicing metrics emitted after causal and mask filtering."""

    total_received: int
    accepted_count: int
    future_rejected_count: int
    before_window_count: int
    masked_count: int
    invalid_numeric_count: int
    vessel_ids: tuple[str, ...]
    slice_count: int
    window_cutoff_ms: int
