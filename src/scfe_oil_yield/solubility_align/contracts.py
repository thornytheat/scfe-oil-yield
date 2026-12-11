"""Typed contracts for shifted centered telemetry alignment and weighting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ChannelMoment:
    """Centered location and dispersion summary for a single telemetry channel."""

    channel_name: str
    count: int
    anchor: float
    mean: float
    variance: float
    std: float
    is_constant: bool
    is_empty: bool
    mean_str: str = "0"
    variance_str: str = "0"

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel_name": self.channel_name,
            "count": self.count,
            "anchor": self.anchor,
            "mean": self.mean,
            "variance": self.variance,
            "std": self.std,
            "is_constant": self.is_constant,
            "is_empty": self.is_empty,
        }


@dataclass(frozen=True)
class AlignedVesselPoint:
    """Standardized telemetry coordinates and bounded confidence weight."""

    sample_id: str
    vessel_id: str
    z_density: float
    z_pressure: float
    z_separator_temp: float
    z_flow: float
    confidence_weight: float
    solubility_index: float

    def feature_vector(self) -> tuple[float, float, float, float]:
        return (self.z_density, self.z_pressure, self.z_separator_temp, self.z_flow)


@dataclass(frozen=True)
class SolubilityAlignmentResult:
    """Full channel moment summary and aligned vessel points for an active window."""

    moments: dict[str, ChannelMoment]
    aligned_points: tuple[AlignedVesselPoint, ...]
    total_active_count: int
    empty_kettle: bool
    max_raw_logit: float
    log_partition: float
