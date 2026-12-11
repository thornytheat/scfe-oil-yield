"""Shifted centered moments and overflow-safe solubility confidence weighting."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Mapping, Sequence

from scfe_oil_yield.vessel_batch_feed.contracts import VesselReading

from .contracts import (
    AlignedVesselPoint,
    ChannelMoment,
    SolubilityAlignmentResult,
)

PRECISION_DIGITS = 34
ZERO_STD_EPS = 1e-12
UNDERFLOW_EXP_FLOOR = -700.0
# Floor for un-normalized intrinsic confidence factors: exp(-700) is still a positive
# finite Decimal while matching the log-domain underflow guard used by softmax weights.
INTRINSIC_CONFIDENCE_FLOOR = -700.0
# Confidence factors are quantized to 18 fractional digits so that feedstock * factor *
# yield products and their pairwise sums stay well inside the 34-digit Decimal context,
# keeping tree reductions exactly associative across arbitrary shard topologies.
INTRINSIC_CONFIDENCE_QUANTUM = Decimal("1e-18")


class SolubilityAlignmentService:
    """Computes cancellation-resistant moments and bounded confidence weights."""

    CHANNELS = (
        ("co2_density_kg_m3", "density"),
        ("pressure_mpa", "pressure"),
        ("separator_temp_k", "separator_temp"),
        ("flow_kg_min", "flow"),
    )

    def compute_shifted_moment(
        self,
        channel_name: str,
        values: Sequence[float],
    ) -> ChannelMoment:
        """Compute mean and population variance with an anchor shift to prevent cancellation."""
        count = len(values)
        if count == 0:
            return ChannelMoment(
                channel_name=channel_name,
                count=0,
                anchor=0.0,
                mean=0.0,
                variance=0.0,
                std=0.0,
                is_constant=True,
                is_empty=True,
            )

        with localcontext() as ctx:
            ctx.prec = PRECISION_DIGITS
            dec_values = [Decimal(repr(float(v))) for v in values]
            # Sort for order-invariant anchor and summation
            dec_values.sort()
            anchor = dec_values[0]
            shifted = [v - anchor for v in dec_values]
            dec_count = Decimal(count)
            shifted_mean = sum(shifted, Decimal(0)) / dec_count
            centered_sq = sum((d - shifted_mean) * (d - shifted_mean) for d in shifted)
            variance_dec = centered_sq / dec_count
            mean_dec = anchor + shifted_mean
            variance = max(0.0, float(variance_dec))
            std = math.sqrt(variance)
            is_constant = std <= ZERO_STD_EPS
            return ChannelMoment(
                channel_name=channel_name,
                count=count,
                anchor=float(anchor),
                mean=float(mean_dec),
                variance=0.0 if is_constant else variance,
                std=0.0 if is_constant else std,
                is_constant=is_constant,
                is_empty=False,
                mean_str=str(mean_dec),
                variance_str="0" if is_constant else str(variance_dec),
            )

    def merge_channel_moments(
        self,
        lhs: ChannelMoment,
        rhs: ChannelMoment,
    ) -> ChannelMoment:
        """Combine two disjoint channel moment summaries without losing offset precision."""
        if lhs.is_empty:
            return rhs
        if rhs.is_empty:
            return lhs

        with localcontext() as ctx:
            ctx.prec = PRECISION_DIGITS
            n1 = Decimal(lhs.count)
            n2 = Decimal(rhs.count)
            total_n = n1 + n2
            m1 = Decimal(lhs.mean_str)
            m2 = Decimal(rhs.mean_str)
            v1 = Decimal(lhs.variance_str)
            v2 = Decimal(rhs.variance_str)
            delta = m2 - m1
            combined_mean = m1 + delta * (n2 / total_n)
            m2_sum = v1 * n1 + v2 * n2 + (delta * delta) * (n1 * n2 / total_n)
            combined_var_dec = m2_sum / total_n
            combined_var = max(0.0, float(combined_var_dec))
            combined_std = math.sqrt(combined_var)
            is_constant = combined_std <= ZERO_STD_EPS
            return ChannelMoment(
                channel_name=lhs.channel_name,
                count=lhs.count + rhs.count,
                anchor=min(lhs.anchor, rhs.anchor),
                mean=float(combined_mean),
                variance=0.0 if is_constant else combined_var,
                std=0.0 if is_constant else combined_std,
                is_constant=is_constant,
                is_empty=False,
                mean_str=str(combined_mean),
                variance_str="0" if is_constant else str(combined_var_dec),
            )

    def safe_normalize_logits(
        self,
        raw_logits: Sequence[float],
    ) -> tuple[list[float], float, float]:
        """Convert arbitrary-magnitude logits into finite probabilities summing to 1."""
        if not raw_logits:
            return [], 0.0, 0.0

        finite_logits = [float(x) for x in raw_logits]
        max_logit = max(finite_logits)
        shifted_exps: list[float] = []
        for logit in finite_logits:
            delta = logit - max_logit
            if delta < UNDERFLOW_EXP_FLOOR:
                shifted_exps.append(0.0)
            else:
                shifted_exps.append(math.exp(delta))

        denom = math.fsum(shifted_exps)
        if denom <= 0.0 or not math.isfinite(denom):
            uniform = 1.0 / len(finite_logits)
            return [uniform] * len(finite_logits), max_logit, max_logit

        log_partition = max_logit + math.log(denom)
        weights = [val / denom for val in shifted_exps]
        return weights, max_logit, log_partition

    def standardize_scalar(self, value: float, moment: ChannelMoment) -> float:
        """Return centered standardized coordinate guarded against zero variance."""
        if moment.is_empty or moment.is_constant or moment.std <= ZERO_STD_EPS:
            return 0.0
        with localcontext() as ctx:
            ctx.prec = PRECISION_DIGITS
            centered = Decimal(repr(float(value))) - Decimal(repr(moment.mean))
            return float(centered / Decimal(repr(moment.std)))

    def _raw_confidence_logit(
        self,
        z_density: float,
        z_pressure: float,
        z_temp: float,
        z_flow: float,
        pressure_spike_scale: float,
    ) -> float:
        """Score solubility stability in log domain; penalizes extreme thermal-pressure swings."""
        deviation_sq = (
            0.35 * (z_density * z_density)
            + 0.40 * (z_pressure * z_pressure)
            + 0.15 * (z_temp * z_temp)
            + 0.10 * (z_flow * z_flow)
        )
        return -pressure_spike_scale * deviation_sq

    def align_readings(
        self,
        readings: Sequence[VesselReading],
        pressure_spike_scale: float = 0.5,
    ) -> SolubilityAlignmentResult:
        """Standardize active vessel readings and emit normalized solubility weights."""
        active = sorted(
            (r for r in readings if r.active and not r.is_padding and not r.is_purge),
            key=lambda item: item.canonical_key(),
        )
        if not active:
            empty_moments = {
                alias: self.compute_shifted_moment(alias, ())
                for _, alias in self.CHANNELS
            }
            return SolubilityAlignmentResult(
                moments=empty_moments,
                aligned_points=(),
                total_active_count=0,
                empty_kettle=True,
                max_raw_logit=0.0,
                log_partition=0.0,
            )

        moments: dict[str, ChannelMoment] = {}
        for attr_name, alias in self.CHANNELS:
            values = [float(getattr(r, attr_name)) for r in active]
            moments[alias] = self.compute_shifted_moment(alias, values)

        z_rows: list[tuple[VesselReading, float, float, float, float]] = []
        raw_logits: list[float] = []
        for reading in active:
            z_d = self.standardize_scalar(reading.co2_density_kg_m3, moments["density"])
            z_p = self.standardize_scalar(reading.pressure_mpa, moments["pressure"])
            z_t = self.standardize_scalar(reading.separator_temp_k, moments["separator_temp"])
            z_f = self.standardize_scalar(reading.flow_kg_min, moments["flow"])
            z_rows.append((reading, z_d, z_p, z_t, z_f))
            raw_logits.append(
                self._raw_confidence_logit(z_d, z_p, z_t, z_f, pressure_spike_scale)
            )

        weights, max_logit, log_partition = self.safe_normalize_logits(raw_logits)
        aligned: list[AlignedVesselPoint] = []
        for (reading, z_d, z_p, z_t, z_f), weight in zip(z_rows, weights):
            sol_index = 0.45 * z_d + 0.35 * z_p - 0.15 * z_t + 0.05 * z_f
            aligned.append(
                AlignedVesselPoint(
                    sample_id=reading.sample_id,
                    vessel_id=reading.vessel_id,
                    z_density=z_d,
                    z_pressure=z_p,
                    z_separator_temp=z_t,
                    z_flow=z_f,
                    confidence_weight=weight,
                    solubility_index=sol_index,
                )
            )

        return SolubilityAlignmentResult(
            moments=moments,
            aligned_points=tuple(aligned),
            total_active_count=len(aligned),
            empty_kettle=False,
            max_raw_logit=max_logit,
            log_partition=log_partition,
        )

    def intrinsic_confidence_factor(self, reading: VesselReading) -> Decimal:
        """Return a shard-invariant confidence factor for one reading.

        The factor is ``exp(-0.5 * deviation_sq)`` computed in 34-digit Decimal arithmetic
        from each reading's own standardized coordinates relative to deterministic global
        channel anchors. Because no normalization across sibling readings is performed,
        splitting a batch into arbitrary shards leaves every per-sample factor unchanged,
        so confidence-weighted yields and gradient contributions stay identical to the
        full-batch reduction.
        """
        deviation_sq = Decimal("0")
        with localcontext() as ctx:
            ctx.prec = PRECISION_DIGITS
            for attr_name, (_, alias), coeff in (
                ("co2_density_kg_m3", self.CHANNELS[0], Decimal("0.35")),
                ("pressure_mpa", self.CHANNELS[1], Decimal("0.40")),
                ("separator_temp_k", self.CHANNELS[2], Decimal("0.15")),
                ("flow_kg_min", self.CHANNELS[3], Decimal("0.10")),
            ):
                z = self._intrinsic_z_score(attr_name, getattr(reading, attr_name))
                deviation_sq += coeff * z * z
            raw_logit = -Decimal("0.5") * deviation_sq
            if raw_logit <= Decimal(INTRINSIC_CONFIDENCE_FLOOR):
                return Decimal(0)
            return raw_logit.exp().quantize(INTRINSIC_CONFIDENCE_QUANTUM)

    def _intrinsic_z_score(self, channel_attr: str, value: float) -> Decimal:
        """Standardize one channel value against the fixed physical design anchors."""
        anchors = {
            "co2_density_kg_m3": (Decimal("780.0"), Decimal("12.0")),
            "pressure_mpa": (Decimal("25.0"), Decimal("2.0")),
            "separator_temp_k": (Decimal("318.0"), Decimal("3.0")),
            "flow_kg_min": (Decimal("4.2"), Decimal("0.5")),
        }
        anchor, scale = anchors[channel_attr]
        with localcontext() as ctx:
            ctx.prec = PRECISION_DIGITS
            return (Decimal(repr(float(value))) - anchor) / scale

    def intrinsic_confidence_factors(
        self,
        readings: Sequence[VesselReading],
    ) -> Mapping[str, Decimal]:
        """Map every active sample id to its deterministic intrinsic confidence factor."""
        return {
            reading.sample_id: self.intrinsic_confidence_factor(reading)
            for reading in readings
            if reading.active and not reading.is_padding and not reading.is_purge
        }
