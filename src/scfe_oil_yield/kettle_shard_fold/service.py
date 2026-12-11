"""Canonical 34-digit Decimal pairwise tree reducer for extractor kettle shards."""

from __future__ import annotations

from decimal import Decimal, localcontext
import hashlib
from typing import Mapping, Sequence

from scfe_oil_yield.vessel_batch_feed.contracts import VesselReading

from .contracts import FoldedYieldReport, KettleBucket

DECIMAL_CONTEXT_PREC = 34
ONE = Decimal("1")


def _normalize_dec_str(value: Decimal) -> str:
    if value == 0:
        return "0"
    text = format(value.normalize(), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _to_dec(value: float | str | Decimal) -> Decimal:
    if isinstance(value, Decimal):
        return value
    if isinstance(value, str):
        return Decimal(value)
    return Decimal(repr(float(value)))


class KettleShardFoldService:
    """Folds extractor vessel readings into exact topology-invariant yield buckets."""

    def pairwise_tree_sum(self, values: Sequence[Decimal]) -> Decimal:
        """Reduce a sequence of Decimals via balanced binary pairwise folding."""
        with localcontext() as ctx:
            ctx.prec = DECIMAL_CONTEXT_PREC
            if not values:
                return Decimal("0")
            level = list(values)
            while len(level) > 1:
                next_level: list[Decimal] = []
                idx = 0
                length = len(level)
                while idx < length:
                    if idx + 1 < length:
                        next_level.append(level[idx] + level[idx + 1])
                    else:
                        next_level.append(level[idx])
                    idx += 2
                level = next_level
            return level[0]

    def _bucket_digest(
        self,
        vessel_id: str,
        count: int,
        weighted_yield_str: str,
        weight_str: str,
    ) -> str:
        raw = f"{vessel_id}|{count}|{weighted_yield_str}|{weight_str}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def _fleet_digest(
        self,
        count: int,
        weighted_yield_str: str,
        weight_str: str,
        buckets: Sequence[KettleBucket],
    ) -> str:
        parts = [f"fleet|{count}|{weighted_yield_str}|{weight_str}"]
        for b in buckets:
            parts.append(f"{b.vessel_id}:{b.canonical_digest}")
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:24]

    def fold_readings(
        self,
        readings: Sequence[VesselReading],
        attenuation_by_vessel: Mapping[str, float] | None = None,
        confidence_by_sample: Mapping[str, Decimal] | None = None,
    ) -> FoldedYieldReport:
        """Fold active readings into exact per-kettle and fleet Decimal totals.

        ``confidence_by_sample`` optionally carries shard-invariant per-sample confidence
        factors (un-normalized, in [0, 1]); when absent every sample defaults to 1.0 so the
        historical feedstock-only weighting is preserved.
        """
        active = sorted(
            (
                r
                for r in readings
                if r.active and not r.is_padding and not r.is_purge and r.feedstock_kg > 0.0
            ),
            key=lambda item: item.canonical_key(),
        )
        if not active:
            empty_digest = self._fleet_digest(0, "0", "0", ())
            return FoldedYieldReport(
                total_sample_count=0,
                total_weighted_yield_str="0",
                total_feedstock_weight_str="0",
                fleet_mean_yield_pct=0.0,
                per_kettle_buckets=(),
                active_sample_ids=(),
                state_digest=empty_digest,
            )

        grouped: dict[str, list[VesselReading]] = {}
        for item in active:
            grouped.setdefault(item.vessel_id, []).append(item)

        buckets: list[KettleBucket] = []
        bucket_yields: list[Decimal] = []
        bucket_weights: list[Decimal] = []

        with localcontext() as ctx:
            ctx.prec = DECIMAL_CONTEXT_PREC
            for vessel_id in sorted(grouped):
                vessel_items = grouped[vessel_id]
                vessel_factor = Decimal("1")
                if attenuation_by_vessel is not None and vessel_id in attenuation_by_vessel:
                    vessel_factor = _to_dec(max(0.0, float(attenuation_by_vessel[vessel_id])))

                item_weights: list[Decimal] = []
                item_yields: list[Decimal] = []
                for reading in vessel_items:
                    confidence = ONE
                    if confidence_by_sample is not None:
                        confidence = confidence_by_sample.get(reading.sample_id, ONE)
                    confidence = max(Decimal(0), min(ONE, _to_dec(confidence)))
                    eff_weight = (
                        _to_dec(reading.feedstock_kg) * vessel_factor * confidence
                    )
                    eff_yield = eff_weight * _to_dec(reading.oil_yield_pct)
                    item_weights.append(eff_weight)
                    item_yields.append(eff_yield)

                sum_weight = self.pairwise_tree_sum(item_weights)
                sum_yield = self.pairwise_tree_sum(item_yields)
                mean_pct = float(sum_yield / sum_weight) if sum_weight > 0 else 0.0
                yield_str = _normalize_dec_str(sum_yield)
                weight_str = _normalize_dec_str(sum_weight)
                digest = self._bucket_digest(
                    vessel_id, len(vessel_items), yield_str, weight_str
                )
                buckets.append(
                    KettleBucket(
                        vessel_id=vessel_id,
                        sample_count=len(vessel_items),
                        weighted_yield_sum_str=yield_str,
                        feedstock_weight_sum_str=weight_str,
                        mean_yield_pct=mean_pct,
                        canonical_digest=digest,
                    )
                )
                bucket_yields.append(sum_yield)
                bucket_weights.append(sum_weight)

            total_yield = self.pairwise_tree_sum(bucket_yields)
            total_weight = self.pairwise_tree_sum(bucket_weights)
            fleet_mean = float(total_yield / total_weight) if total_weight > 0 else 0.0
            total_yield_str = _normalize_dec_str(total_yield)
            total_weight_str = _normalize_dec_str(total_weight)

        active_ids = tuple(item.sample_id for item in active)
        fleet_digest = self._fleet_digest(
            len(active), total_yield_str, total_weight_str, buckets
        )
        return FoldedYieldReport(
            total_sample_count=len(active),
            total_weighted_yield_str=total_yield_str,
            total_feedstock_weight_str=total_weight_str,
            fleet_mean_yield_pct=fleet_mean,
            per_kettle_buckets=tuple(buckets),
            active_sample_ids=active_ids,
            state_digest=fleet_digest,
        )

    def merge_reports(self, reports: Sequence[FoldedYieldReport]) -> FoldedYieldReport:
        """Associatively merge partial shard or micro-slice folded yield reports."""
        if not reports:
            return self.fold_readings(())

        bucket_map: dict[str, list[KettleBucket]] = {}
        sample_ids: set[str] = set()
        for rep in reports:
            sample_ids.update(rep.active_sample_ids)
            for bucket in rep.per_kettle_buckets:
                bucket_map.setdefault(bucket.vessel_id, []).append(bucket)

        merged_buckets: list[KettleBucket] = []
        all_yields: list[Decimal] = []
        all_weights: list[Decimal] = []
        total_count = 0

        with localcontext() as ctx:
            ctx.prec = DECIMAL_CONTEXT_PREC
            for vessel_id in sorted(bucket_map):
                partials = sorted(
                    bucket_map[vessel_id],
                    key=lambda b: (b.canonical_digest, b.sample_count),
                )
                v_count = sum(b.sample_count for b in partials)
                v_yield = self.pairwise_tree_sum(
                    [_to_dec(b.weighted_yield_sum_str) for b in partials]
                )
                v_weight = self.pairwise_tree_sum(
                    [_to_dec(b.feedstock_weight_sum_str) for b in partials]
                )
                if v_count <= 0 and v_weight == 0 and v_yield == 0:
                    continue
                v_mean = float(v_yield / v_weight) if v_weight > 0 else 0.0
                y_str = _normalize_dec_str(v_yield)
                w_str = _normalize_dec_str(v_weight)
                merged_buckets.append(
                    KettleBucket(
                        vessel_id=vessel_id,
                        sample_count=v_count,
                        weighted_yield_sum_str=y_str,
                        feedstock_weight_sum_str=w_str,
                        mean_yield_pct=v_mean,
                        canonical_digest=self._bucket_digest(vessel_id, v_count, y_str, w_str),
                    )
                )
                all_yields.append(v_yield)
                all_weights.append(v_weight)
                total_count += v_count

            fleet_yield = self.pairwise_tree_sum(all_yields)
            fleet_weight = self.pairwise_tree_sum(all_weights)
            fleet_mean = float(fleet_yield / fleet_weight) if fleet_weight > 0 else 0.0
            fy_str = _normalize_dec_str(fleet_yield)
            fw_str = _normalize_dec_str(fleet_weight)

        fleet_digest = self._fleet_digest(total_count, fy_str, fw_str, merged_buckets)
        return FoldedYieldReport(
            total_sample_count=total_count,
            total_weighted_yield_str=fy_str,
            total_feedstock_weight_str=fw_str,
            fleet_mean_yield_pct=fleet_mean,
            per_kettle_buckets=tuple(merged_buckets),
            active_sample_ids=tuple(sorted(sample_ids)),
            state_digest=fleet_digest,
        )

    def retract_vessel(
        self,
        report: FoldedYieldReport,
        vessel_id: str,
        retracted_sample_ids: Sequence[str] | None = None,
    ) -> FoldedYieldReport:
        """Exact signed removal of a late-retracted vessel bucket without floating drift."""
        removed_ids = set(retracted_sample_ids or ())
        remaining_buckets = [b for b in report.per_kettle_buckets if b.vessel_id != vessel_id]
        if len(remaining_buckets) == len(report.per_kettle_buckets):
            return report

        with localcontext() as ctx:
            ctx.prec = DECIMAL_CONTEXT_PREC
            rem_yield = self.pairwise_tree_sum(
                [_to_dec(b.weighted_yield_sum_str) for b in remaining_buckets]
            )
            rem_weight = self.pairwise_tree_sum(
                [_to_dec(b.feedstock_weight_sum_str) for b in remaining_buckets]
            )
            rem_count = sum(b.sample_count for b in remaining_buckets)
            rem_mean = float(rem_yield / rem_weight) if rem_weight > 0 else 0.0
            fy_str = _normalize_dec_str(rem_yield)
            fw_str = _normalize_dec_str(rem_weight)

        active_ids = tuple(
            sid for sid in report.active_sample_ids if sid not in removed_ids
        )
        digest = self._fleet_digest(rem_count, fy_str, fw_str, remaining_buckets)
        return FoldedYieldReport(
            total_sample_count=rem_count,
            total_weighted_yield_str=fy_str,
            total_feedstock_weight_str=fw_str,
            fleet_mean_yield_pct=rem_mean,
            per_kettle_buckets=tuple(remaining_buckets),
            active_sample_ids=active_ids,
            state_digest=digest,
        )
