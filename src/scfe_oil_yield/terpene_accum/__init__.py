"""Micro-slice terpene yield gradient accumulation with clipping and epoch fencing."""

from .contracts import (
    AccumulatedStepResult,
    GradientMicroEntry,
    TerpeneModelConfig,
)
from .service import TerpeneGradientAccumulator

__all__ = [
    "AccumulatedStepResult",
    "GradientMicroEntry",
    "TerpeneGradientAccumulator",
    "TerpeneModelConfig",
]
