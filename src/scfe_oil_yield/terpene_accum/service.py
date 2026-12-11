"""Exact canonical micro-slice gradient accumulator with L2 clipping and epoch fence."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Mapping, Sequence

from scfe_oil_yield.kettle_shard_fold.contracts import FoldedYieldReport
from scfe_oil_yield.pressure_anomaly.contracts import AnomalyArbitrationReport
from scfe_oil_yield.vessel_batch_feed.contracts import VesselReading

from .contracts import (
    AccumulatedStepResult,
    GradientMicroEntry,
    TerpeneModelConfig,
)

GRAD_DECIMAL_PREC = 34
FEATURE_SCALES = (
    Decimal("800"),
    Decimal("25"),
    Decimal("320"),
    Decimal("5"),
)


def _dec(value: float | str | Decimal) -> Decimal:
    if isinstance(value, Decimal):
        return value
    if isinstance(value, str):
        return Decimal(value)
    return Decimal(repr(float(value)))


def _pairwise_dec_sum(items: Sequence[Decimal]) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = GRAD_DECIMAL_PREC
        if not items:
            return Decimal("0")
        level = list(items)
        while len(level) > 1:
            nxt: list[Decimal] = []
            idx = 0
            n = len(level)
            while idx < n:
                if idx + 1 < n:
                    nxt.append(level[idx] + level[idx + 1])
                else:
                    nxt.append(level[idx])
                idx += 2
            level = nxt
        return level[0]


class TerpeneGradientAccumulator:
    """Accumulates micro-slice yield gradients invariant to chunk partitioning."""

    def __init__(
        self,
        config: TerpeneModelConfig | None = None,
        calibration_epoch: int = 1,
        generation_fence: int = 0,
    ) -> None:
        self._config = config or TerpeneModelConfig()
        self._weights: tuple[Decimal, Decimal, Decimal, Decimal] = tuple(
            _dec(w) for w in self._config.initial_weights
        )
        self._step_index = 0
        self._calibration_epoch = calibration_epoch
        self._generation_fence = generation_fence
        self._pending: dict[tuple[str, int, str], GradientMicroEntry] = {}
        self._rejected_stale = 0
        self._weight_snapshots: dict[int, tuple[Decimal, Decimal, Decimal, Decimal]] = {
            0: self._weights
        }

    @property
    def weights(self) -> tuple[float, float, float, float]:
        return tuple(float(w) for w in self._weights)

    @property
    def step_index(self) -> int:
        return self._step_index

    @property
    def calibration_epoch(self) -> int:
        return self._calibration_epoch

    @property
    def generation_fence(self) -> int:
        return self._generation_fence

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def _scaled_features(self, reading: VesselReading) -> tuple[Decimal, Decimal, Decimal, Decimal]:
        with localcontext() as ctx:
            ctx.prec = GRAD_DECIMAL_PREC
            return (
                (_dec(reading.co2_density_kg_m3) - FEATURE_SCALES[0]) / FEATURE_SCALES[0],
                (_dec(reading.pressure_mpa) - FEATURE_SCALES[1]) / FEATURE_SCALES[1],
                (_dec(reading.separator_temp_k) - FEATURE_SCALES[2]) / FEATURE_SCALES[2],
                (_dec(reading.flow_kg_min) - FEATURE_SCALES[3]) / FEATURE_SCALES[3],
            )

    def accumulate_micro_slice(
        self,
        readings: Sequence[VesselReading],
        generation: int,
        attenuation_by_vessel: Mapping[str, float] | None = None,
        arbitration: AnomalyArbitrationReport | None = None,
        confidence_by_sample: Mapping[str, Decimal] | None = None,
    ) -> int:
        """Buffer exact per-sample gradients for one micro slice under generation fence."""
        if generation != self._generation_fence:
            self._rejected_stale += len(readings)
            return 0

        atten_map: Mapping[str, float] = (
            arbitration.attenuation_by_vessel
            if arbitration is not None
            else (attenuation_by_vessel or {})
        )

        accepted = 0
        with localcontext() as ctx:
            ctx.prec = GRAD_DECIMAL_PREC
            ridge = _dec(self._config.ridge_penalty)
            one = Decimal("1")
            for reading in readings:
                if (
                    not reading.active
                    or reading.is_padding
                    or reading.is_purge
                    or reading.feedstock_kg <= 0.0
                ):
                    continue
                if reading.calibration_epoch < self._calibration_epoch:
                    self._rejected_stale += 1
                    continue

                factor = _dec(max(0.0, float(atten_map.get(reading.vessel_id, 1.0))))
                if factor <= 0:
                    continue

                confidence = one
                if confidence_by_sample is not None:
                    confidence = confidence_by_sample.get(reading.sample_id, one)
                confidence = max(Decimal(0), min(one, _dec(confidence)))
                eff_weight = _dec(reading.feedstock_kg) * factor * confidence
                feats = self._scaled_features(reading)
                pred = _pairwise_dec_sum(
                    [w * f for w, f in zip(self._weights, feats)]
                )
                target = _dec(reading.oil_yield_pct)
                residual = pred - target
                grads = tuple(
                    str((eff_weight * (residual * f + ridge * w)).normalize())
                    for f, w in zip(feats, self._weights)
                )
                key = reading.canonical_key()
                self._pending[key] = GradientMicroEntry(
                    canonical_key=key,
                    sample_id=reading.sample_id,
                    vessel_id=reading.vessel_id,
                    calibration_epoch=reading.calibration_epoch,
                    generation=generation,
                    grad_components=grads,
                    effective_weight_str=str(eff_weight.normalize()),
                    residual_str=str(residual.normalize()),
                )
                accepted += 1
        return accepted

    def commit_step(
        self,
        generation: int,
        folded_report: FoldedYieldReport | None = None,
    ) -> AccumulatedStepResult:
        """Fold all buffered micro slices canonically, clip L2 norm, decay LR, and update."""
        if generation != self._generation_fence:
            raise ValueError(
                f"stale generation commit blocked: got={generation}, fence={self._generation_fence}"
            )

        effective_lr = self._config.learning_rate * (
            self._config.cycle_decay ** self._step_index
        )
        if not self._pending:
            return AccumulatedStepResult(
                step_index=self._step_index,
                calibration_epoch=self._calibration_epoch,
                generation=generation,
                sample_count=0,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                effective_lr=effective_lr,
                mean_gradient=(0.0, 0.0, 0.0, 0.0),
                updated_weights=self.weights,
                rejected_stale_count=self._rejected_stale,
            )

        ordered_entries = [self._pending[k] for k in sorted(self._pending)]
        if folded_report is not None and folded_report.active_sample_ids:
            allowed_ids = set(folded_report.active_sample_ids)
            ordered_entries = [e for e in ordered_entries if e.sample_id in allowed_ids]

        if not ordered_entries:
            self._pending.clear()
            return AccumulatedStepResult(
                step_index=self._step_index,
                calibration_epoch=self._calibration_epoch,
                generation=generation,
                sample_count=0,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                effective_lr=effective_lr,
                mean_gradient=(0.0, 0.0, 0.0, 0.0),
                updated_weights=self.weights,
                rejected_stale_count=self._rejected_stale,
            )

        with localcontext() as ctx:
            ctx.prec = GRAD_DECIMAL_PREC
            total_weight = _pairwise_dec_sum(
                [_dec(e.effective_weight_str) for e in ordered_entries]
            )
            if total_weight <= 0:
                mean_grad_dec = (Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0"))
            else:
                mean_grad_dec = tuple(
                    _pairwise_dec_sum([_dec(e.grad_components[dim]) for e in ordered_entries])
                    / total_weight
                    for dim in range(4)
                )

            sq_norm = _pairwise_dec_sum([g * g for g in mean_grad_dec])
            raw_norm = math.sqrt(max(0.0, float(sq_norm)))
            clip_limit = float(self._config.l2_clip_norm)
            was_clipped = raw_norm > clip_limit and clip_limit > 0.0
            if was_clipped:
                scale = _dec(clip_limit) / _dec(raw_norm)
                clipped_grad_dec = tuple(g * scale for g in mean_grad_dec)
                clipped_norm = clip_limit
            else:
                clipped_grad_dec = mean_grad_dec
                clipped_norm = raw_norm

            lr_dec = _dec(effective_lr)
            self._weights = tuple(
                w - lr_dec * g for w, g in zip(self._weights, clipped_grad_dec)
            )
            self._step_index += 1
            self._weight_snapshots[self._step_index] = self._weights

        sample_count = len(ordered_entries)
        stale_count = self._rejected_stale
        self._pending.clear()
        self._rejected_stale = 0

        return AccumulatedStepResult(
            step_index=self._step_index,
            calibration_epoch=self._calibration_epoch,
            generation=generation,
            sample_count=sample_count,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            effective_lr=effective_lr,
            mean_gradient=tuple(float(g) for g in clipped_grad_dec),
            updated_weights=self.weights,
            rejected_stale_count=stale_count,
        )

    def restore_persisted_state(
        self,
        generation: int,
        step_index: int,
        weights: Sequence[float],
    ) -> None:
        """Rebuild in-memory model state from the SQLite checkpoint after a restart."""
        if generation < self._generation_fence:
            raise ValueError("restored generation cannot move behind the current fence")
        restored = tuple(_dec(w) for w in weights)
        if len(restored) != 4:
            raise ValueError("persisted model weights must contain exactly four components")
        self._pending.clear()
        self._rejected_stale = 0
        self._generation_fence = int(generation)
        self._step_index = int(step_index)
        self._weights = restored
        self._weight_snapshots = {self._step_index: self._weights, 0: self._weight_snapshots[0]}

    def reset_on_fence_change(
        self,
        new_generation: int,
        new_calibration_epoch: int | None = None,
        restore_step_index: int | None = None,
    ) -> None:
        """Clear pending stale deltas and update generation fence after rollback/retraction."""
        self._pending.clear()
        self._rejected_stale = 0
        self._generation_fence = new_generation
        if new_calibration_epoch is not None:
            self._calibration_epoch = new_calibration_epoch
        if restore_step_index is not None and restore_step_index in self._weight_snapshots:
            self._weights = self._weight_snapshots[restore_step_index]
            self._step_index = restore_step_index
        else:
            self._weights = tuple(_dec(w) for w in self._config.initial_weights)
            self._step_index = 0
            self._weight_snapshots = {0: self._weights}
