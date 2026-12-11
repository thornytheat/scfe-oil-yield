"""Typed contracts for micro-slice terpene yield model gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TerpeneModelConfig:
    """Hyperparameters and epoch fence for supercritical oil yield regression."""

    learning_rate: float = 0.05
    l2_clip_norm: float = 2.0
    cycle_decay: float = 0.92
    ridge_penalty: float = 1e-4
    initial_weights: tuple[float, float, float, float] = (0.01, 0.02, -0.005, 0.01)


@dataclass(frozen=True)
class GradientMicroEntry:
    """Canonical Decimal-backed per-sample gradient entry buffered before step commit."""

    canonical_key: tuple[str, int, str]
    sample_id: str
    vessel_id: str
    calibration_epoch: int
    generation: int
    grad_components: tuple[str, str, str, str]
    effective_weight_str: str
    residual_str: str


@dataclass(frozen=True)
class AccumulatedStepResult:
    """Outcome of a clipped, decayed terpene yield model gradient step."""

    step_index: int
    calibration_epoch: int
    generation: int
    sample_count: int
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    effective_lr: float
    mean_gradient: tuple[float, float, float, float]
    updated_weights: tuple[float, float, float, float]
    rejected_stale_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "calibration_epoch": self.calibration_epoch,
            "generation": self.generation,
            "sample_count": self.sample_count,
            "raw_grad_norm": self.raw_grad_norm,
            "clipped_grad_norm": self.clipped_grad_norm,
            "was_clipped": self.was_clipped,
            "effective_lr": self.effective_lr,
            "mean_gradient": list(self.mean_gradient),
            "updated_weights": list(self.updated_weights),
            "rejected_stale_count": self.rejected_stale_count,
        }
