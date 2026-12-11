"""Robust separator surge attenuation, extreme-score scaling, and stale-revision guard."""

from __future__ import annotations

import math
import statistics
from typing import Mapping, Sequence

from scfe_oil_yield.solubility_align.contracts import SolubilityAlignmentResult
from scfe_oil_yield.vessel_batch_feed.contracts import VesselReading

from .contracts import (
    AnomalyArbitrationReport,
    AnomalyPolicy,
    VesselAnomalyVerdict,
)

EXP_UNDERFLOW_LIMIT = -700.0
MAD_SCALE_CONSISTENCY = 1.4826
MIN_SCALE_FLOOR = 1e-6
# Fixed physical operating envelope used by the shard-invariant intrinsic arbitration path.
# Anchors are derived from the telemetry design baselines (~25 MPa / ~318 K) so that a
# vessel's attenuation depends only on its own readings, never on which other vessels or
# shards happen to share the same request.
INTRINSIC_PRESSURE_ANCHOR_MPA = 25.0
INTRINSIC_PRESSURE_SCALE_MPA = 2.0
INTRINSIC_TEMP_ANCHOR_K = 318.0
INTRINSIC_TEMP_SCALE_K = 4.0


class PressureAnomalyArbiter:
    """Attenuates or quarantines outlier vessels and rejects stale revisions."""

    def __init__(
        self,
        policy: AnomalyPolicy | None = None,
        active_generation: int = 0,
    ) -> None:
        self._policy = policy or AnomalyPolicy()
        self._active_generation = active_generation
        self._min_calibration_epoch = self._policy.min_calibration_epoch
        self._vessel_revision_watermark: dict[str, int] = {}

    @property
    def active_generation(self) -> int:
        return self._active_generation

    @property
    def min_calibration_epoch(self) -> int:
        return self._min_calibration_epoch

    def reset_generation_fence(
        self,
        new_generation: int,
        min_calibration_epoch: int | None = None,
    ) -> None:
        """Advance generation fence on rollback/retraction and clear revision cache."""
        if new_generation < self._active_generation:
            raise ValueError("new_generation cannot move backward")
        self._active_generation = new_generation
        if min_calibration_epoch is not None:
            self._min_calibration_epoch = min_calibration_epoch
        self._vessel_revision_watermark.clear()

    def normalize_extreme_scores(self, raw_scores: Mapping[str, float]) -> dict[str, float]:
        """Map arbitrary-range scores to finite normalized trust weights summing to 1."""
        if not raw_scores:
            return {}
        ordered_keys = sorted(raw_scores)
        finite_scores = [float(raw_scores[k]) for k in ordered_keys]
        max_score = max(finite_scores)
        scaled_exps: list[float] = []
        for score in finite_scores:
            delta = score - max_score
            if delta < EXP_UNDERFLOW_LIMIT:
                scaled_exps.append(0.0)
            else:
                scaled_exps.append(math.exp(delta))
        total = math.fsum(scaled_exps)
        if total <= 0.0 or not math.isfinite(total):
            uniform = 1.0 / len(ordered_keys)
            return {k: uniform for k in ordered_keys}
        return {k: val / total for k, val in zip(ordered_keys, scaled_exps)}

    def _robust_center_and_scale(self, values: Sequence[float]) -> tuple[float, float]:
        """Compute median and robust dispersion scale resistant to single-kettle spikes."""
        if not values:
            return 0.0, 1.0
        sorted_vals = sorted(float(v) for v in values)
        med = statistics.median(sorted_vals)
        abs_devs = [abs(v - med) for v in sorted_vals]
        mad = statistics.median(abs_devs) * MAD_SCALE_CONSISTENCY
        if mad > MIN_SCALE_FLOOR:
            return med, mad
        # Fallback when >50% samples are identical: use smallest non-zero deviation or floor
        non_zero = [d for d in abs_devs if d > MIN_SCALE_FLOOR]
        if non_zero:
            return med, min(non_zero)
        return med, 1.0

    def _vessel_attenuation(self, robust_dev: float) -> tuple[str, float, str]:
        if robust_dev >= self._policy.quarantine_threshold:
            return "quarantined", 0.0, "separator_surge_quarantine"
        if robust_dev >= self._policy.attenuate_threshold:
            span = max(
                1e-9,
                self._policy.quarantine_threshold - self._policy.attenuate_threshold,
            )
            ratio = (robust_dev - self._policy.attenuate_threshold) / span
            weight = 1.0 - ratio * (1.0 - self._policy.min_attenuated_weight)
            bounded = max(self._policy.min_attenuated_weight, min(1.0, weight))
            return "attenuated", bounded, "elevated_separator_deviation"
        return "normal", 1.0, "within_operating_envelope"

    def evaluate_vessels(
        self,
        readings: Sequence[VesselReading],
        alignment: SolubilityAlignmentResult | None = None,
        submission_generation: int | None = None,
        record_watermarks: bool = True,
    ) -> AnomalyArbitrationReport:
        """Evaluate each active extractor kettle for surges and stale revisions."""
        if submission_generation is not None and submission_generation < self._active_generation:
            stale_vessels = tuple(sorted({r.vessel_id for r in readings}))
            verdicts = tuple(
                VesselAnomalyVerdict(
                    vessel_id=vid,
                    status="rejected_stale",
                    robust_deviation=0.0,
                    raw_surge_score=-1000.0,
                    normalized_trust_weight=0.0,
                    attenuation_factor=0.0,
                    max_revision=0,
                    reason=(
                        f"stale_generation: got={submission_generation}, "
                        f"fence={self._active_generation}"
                    ),
                )
                for vid in stale_vessels
            )
            return AnomalyArbitrationReport(
                active_generation=self._active_generation,
                min_calibration_epoch=self._min_calibration_epoch,
                verdicts=verdicts,
                attenuation_by_vessel={vid: 0.0 for vid in stale_vessels},
                quarantined_vessels=(),
                rejected_stale_vessels=stale_vessels,
                trust_weight_sum=0.0,
            )

        active = [
            r for r in readings if r.active and not r.is_padding and not r.is_purge
        ]
        by_vessel: dict[str, list[VesselReading]] = {}
        for item in active:
            by_vessel.setdefault(item.vessel_id, []).append(item)

        if not by_vessel:
            return AnomalyArbitrationReport(
                active_generation=self._active_generation,
                min_calibration_epoch=self._min_calibration_epoch,
                verdicts=(),
                attenuation_by_vessel={},
                quarantined_vessels=(),
                rejected_stale_vessels=(),
                trust_weight_sum=0.0,
            )

        fresh_vessels: dict[str, list[VesselReading]] = {}
        stale_verdicts: list[VesselAnomalyVerdict] = []
        rejected_stale: list[str] = []

        for vessel_id in sorted(by_vessel):
            items = by_vessel[vessel_id]
            max_rev = max(item.revision for item in items)
            min_epoch = min(item.calibration_epoch for item in items)
            prev_rev = self._vessel_revision_watermark.get(vessel_id, 0)
            if min_epoch < self._min_calibration_epoch or max_rev < prev_rev:
                rejected_stale.append(vessel_id)
                stale_verdicts.append(
                    VesselAnomalyVerdict(
                        vessel_id=vessel_id,
                        status="rejected_stale",
                        robust_deviation=0.0,
                        raw_surge_score=-1000.0,
                        normalized_trust_weight=0.0,
                        attenuation_factor=0.0,
                        max_revision=max_rev,
                        reason="stale_revision_or_epoch",
                    )
                )
            else:
                fresh_vessels[vessel_id] = items

        # Compute fleet robust baselines from fresh vessel medians
        vessel_p_med: dict[str, float] = {}
        vessel_t_med: dict[str, float] = {}
        for vid, items in fresh_vessels.items():
            vessel_p_med[vid] = statistics.median([r.pressure_mpa for r in items])
            vessel_t_med[vid] = statistics.median([r.separator_temp_k for r in items])

        fleet_p_center, fleet_p_scale = self._robust_center_and_scale(
            list(vessel_p_med.values())
        )
        fleet_t_center, fleet_t_scale = self._robust_center_and_scale(
            list(vessel_t_med.values())
        )

        # Optional solubility index penalty if alignment is provided
        sol_penalty: dict[str, float] = {}
        if alignment is not None and alignment.aligned_points:
            by_v_sol: dict[str, list[float]] = {}
            for pt in alignment.aligned_points:
                by_v_sol.setdefault(pt.vessel_id, []).append(abs(pt.solubility_index))
            for vid, vals in by_v_sol.items():
                sol_penalty[vid] = statistics.median(vals)

        raw_scores: dict[str, float] = {}
        dev_by_vessel: dict[str, float] = {}
        for vid in sorted(fresh_vessels):
            p_dev = abs(vessel_p_med[vid] - fleet_p_center) / fleet_p_scale
            t_dev = abs(vessel_t_med[vid] - fleet_t_center) / fleet_t_scale
            combined_dev = (
                self._policy.pressure_weight * p_dev
                + self._policy.temp_weight * t_dev
            )
            extra = 0.1 * sol_penalty.get(vid, 0.0)
            dev_by_vessel[vid] = combined_dev
            raw_scores[vid] = -(combined_dev + extra)

        trust_weights = self.normalize_extreme_scores(raw_scores)
        verdicts: list[VesselAnomalyVerdict] = list(stale_verdicts)
        attenuation_map: dict[str, float] = {vid: 0.0 for vid in rejected_stale}
        quarantined: list[str] = []

        for vid in sorted(fresh_vessels):
            dev = dev_by_vessel[vid]
            status, atten, reason = self._vessel_attenuation(dev)
            max_rev = max(item.revision for item in fresh_vessels[vid])
            if record_watermarks and status != "quarantined":
                self._vessel_revision_watermark[vid] = max(
                    self._vessel_revision_watermark.get(vid, 0), max_rev
                )
            if status == "quarantined":
                quarantined.append(vid)
            attenuation_map[vid] = atten
            verdicts.append(
                VesselAnomalyVerdict(
                    vessel_id=vid,
                    status=status,
                    robust_deviation=dev,
                    raw_surge_score=raw_scores[vid],
                    normalized_trust_weight=trust_weights.get(vid, 0.0),
                    attenuation_factor=atten,
                    max_revision=max_rev,
                    reason=reason,
                )
            )

        verdicts.sort(key=lambda item: item.vessel_id)
        return AnomalyArbitrationReport(
            active_generation=self._active_generation,
            min_calibration_epoch=self._min_calibration_epoch,
            verdicts=tuple(verdicts),
            attenuation_by_vessel=attenuation_map,
            quarantined_vessels=tuple(sorted(quarantined)),
            rejected_stale_vessels=tuple(sorted(rejected_stale)),
            trust_weight_sum=math.fsum(trust_weights.values()),
        )

    def evaluate_vessels_intrinsic(
        self,
        readings: Sequence[VesselReading],
        submission_generation: int | None = None,
        record_watermarks: bool = True,
    ) -> AnomalyArbitrationReport:
        """Arbitrate vessels against fixed physical envelopes.

        The verdict for a vessel is a pure function of its own readings, so splitting the
        same logical batch into arbitrary shards (or interleaving it with overlapping
        batches) yields exactly the same per-vessel attenuation as the full batch. Fleet
        relative-median arbitration remains available via :meth:`evaluate_vessels`.
        """
        if submission_generation is not None and submission_generation < self._active_generation:
            stale_vessels = tuple(sorted({r.vessel_id for r in readings}))
            verdicts = tuple(
                VesselAnomalyVerdict(
                    vessel_id=vid,
                    status="rejected_stale",
                    robust_deviation=0.0,
                    raw_surge_score=-1000.0,
                    normalized_trust_weight=0.0,
                    attenuation_factor=0.0,
                    max_revision=0,
                    reason=(
                        f"stale_generation: got={submission_generation}, "
                        f"fence={self._active_generation}"
                    ),
                )
                for vid in stale_vessels
            )
            return AnomalyArbitrationReport(
                active_generation=self._active_generation,
                min_calibration_epoch=self._min_calibration_epoch,
                verdicts=verdicts,
                attenuation_by_vessel={vid: 0.0 for vid in stale_vessels},
                quarantined_vessels=(),
                rejected_stale_vessels=stale_vessels,
                trust_weight_sum=0.0,
            )

        active = [
            r for r in readings if r.active and not r.is_padding and not r.is_purge
        ]
        by_vessel: dict[str, list[VesselReading]] = {}
        for item in active:
            by_vessel.setdefault(item.vessel_id, []).append(item)

        if not by_vessel:
            return AnomalyArbitrationReport(
                active_generation=self._active_generation,
                min_calibration_epoch=self._min_calibration_epoch,
                verdicts=(),
                attenuation_by_vessel={},
                quarantined_vessels=(),
                rejected_stale_vessels=(),
                trust_weight_sum=0.0,
            )

        fresh_vessels: dict[str, list[VesselReading]] = {}
        stale_verdicts: list[VesselAnomalyVerdict] = []
        rejected_stale: list[str] = []
        for vessel_id in sorted(by_vessel):
            items = by_vessel[vessel_id]
            max_rev = max(item.revision for item in items)
            min_epoch = min(item.calibration_epoch for item in items)
            prev_rev = self._vessel_revision_watermark.get(vessel_id, 0)
            if min_epoch < self._min_calibration_epoch or max_rev < prev_rev:
                rejected_stale.append(vessel_id)
                stale_verdicts.append(
                    VesselAnomalyVerdict(
                        vessel_id=vessel_id,
                        status="rejected_stale",
                        robust_deviation=0.0,
                        raw_surge_score=-1000.0,
                        normalized_trust_weight=0.0,
                        attenuation_factor=0.0,
                        max_revision=max_rev,
                        reason="stale_revision_or_epoch",
                    )
                )
            else:
                fresh_vessels[vessel_id] = items

        raw_scores: dict[str, float] = {}
        dev_by_vessel: dict[str, float] = {}
        for vid in sorted(fresh_vessels):
            items = fresh_vessels[vid]
            p_med = statistics.median([r.pressure_mpa for r in items])
            t_med = statistics.median([r.separator_temp_k for r in items])
            p_dev = abs(p_med - INTRINSIC_PRESSURE_ANCHOR_MPA) / INTRINSIC_PRESSURE_SCALE_MPA
            t_dev = abs(t_med - INTRINSIC_TEMP_ANCHOR_K) / INTRINSIC_TEMP_SCALE_K
            combined_dev = (
                self._policy.pressure_weight * p_dev
                + self._policy.temp_weight * t_dev
            )
            dev_by_vessel[vid] = combined_dev
            raw_scores[vid] = -combined_dev

        trust_weights = self.normalize_extreme_scores(raw_scores)
        verdicts: list[VesselAnomalyVerdict] = list(stale_verdicts)
        attenuation_map: dict[str, float] = {vid: 0.0 for vid in rejected_stale}
        quarantined: list[str] = []

        for vid in sorted(fresh_vessels):
            dev = dev_by_vessel[vid]
            status, atten, reason = self._vessel_attenuation(dev)
            max_rev = max(item.revision for item in fresh_vessels[vid])
            if record_watermarks and status != "quarantined":
                self._vessel_revision_watermark[vid] = max(
                    self._vessel_revision_watermark.get(vid, 0), max_rev
                )
            if status == "quarantined":
                quarantined.append(vid)
            attenuation_map[vid] = atten
            verdicts.append(
                VesselAnomalyVerdict(
                    vessel_id=vid,
                    status=status,
                    robust_deviation=dev,
                    raw_surge_score=raw_scores[vid],
                    normalized_trust_weight=trust_weights.get(vid, 0.0),
                    attenuation_factor=atten,
                    max_revision=max_rev,
                    reason=reason,
                )
            )

        verdicts.sort(key=lambda item: item.vessel_id)
        return AnomalyArbitrationReport(
            active_generation=self._active_generation,
            min_calibration_epoch=self._min_calibration_epoch,
            verdicts=tuple(verdicts),
            attenuation_by_vessel=attenuation_map,
            quarantined_vessels=tuple(sorted(quarantined)),
            rejected_stale_vessels=tuple(sorted(rejected_stale)),
            trust_weight_sum=math.fsum(trust_weights.values()),
        )
