"""Causal extraction window slicing, mask isolation, and canonical ordering."""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

from .contracts import (
    ExtractionSliceConfig,
    FeedSliceSummary,
    MaskedReadingSlot,
    VesselReading,
)


class VesselBatchFeedService:
    """Slices extractor vessel telemetry with strict causal and mask isolation."""

    NUMERIC_FIELDS = (
        "co2_density_kg_m3",
        "pressure_mpa",
        "separator_temp_k",
        "flow_kg_min",
        "oil_yield_pct",
        "feedstock_kg",
    )

    def parse_readings(self, payload: dict[str, Any]) -> tuple[VesselReading, ...]:
        """Parse a JSON-compatible telemetry payload into typed readings."""
        raw_items = payload.get("readings", [])
        default_epoch = int(payload.get("calibration_epoch", 1))
        parsed: list[VesselReading] = []
        for item in raw_items:
            enriched = dict(item)
            enriched.setdefault("calibration_epoch", default_epoch)
            parsed.append(VesselReading.from_dict(enriched))
        return tuple(parsed)

    def has_finite_numerics(self, reading: VesselReading) -> bool:
        """Return True iff every numeric telemetry channel is finite."""
        for field_name in self.NUMERIC_FIELDS:
            value = getattr(reading, field_name)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                return False
        return True

    def inspect_mask(self, reading: VesselReading) -> tuple[bool, str]:
        """Determine whether a reading is a zero-contribution masked slot."""
        if reading.is_padding:
            return True, "padding_slot"
        if reading.is_purge:
            return True, "co2_purge_cycle"
        if not reading.active:
            return True, "vessel_inactive"
        if reading.feedstock_kg <= 0.0:
            return True, "non_positive_feedstock"
        return False, "active"

    def is_within_causal_window(
        self,
        reading: VesselReading,
        config: ExtractionSliceConfig,
    ) -> tuple[bool, str]:
        """Enforce causal upper bound and optional lower bound on timestamps."""
        if reading.sample_ts_ms > config.window_cutoff_ms:
            return False, "future_timestamp"
        if config.window_start_ms is not None and reading.sample_ts_ms < config.window_start_ms:
            return False, "before_window_start"
        return True, "in_window"

    def canonical_sort(self, readings: Iterable[VesselReading]) -> list[VesselReading]:
        """Return readings ordered by canonical (vessel_id, sample_ts_ms, sample_id)."""
        return sorted(readings, key=lambda item: item.canonical_key())

    def deduplicate_samples(self, readings: Sequence[VesselReading]) -> list[VesselReading]:
        """Keep the highest-revision reading per canonical sample_id deterministically."""
        by_id: dict[str, VesselReading] = {}
        for item in readings:
            existing = by_id.get(item.sample_id)
            if existing is None:
                by_id[item.sample_id] = item
                continue
            if (item.revision, item.sample_ts_ms) > (existing.revision, existing.sample_ts_ms):
                by_id[item.sample_id] = item
        return self.canonical_sort(by_id.values())

    def filter_and_mask(
        self,
        readings: Sequence[VesselReading],
        config: ExtractionSliceConfig,
    ) -> tuple[list[VesselReading], list[MaskedReadingSlot], FeedSliceSummary]:
        """Apply causal cutoff, finiteness check, purge/padding masking, and sorting."""
        if config.micro_slice_size <= 0:
            raise ValueError("micro_slice_size must be positive")

        accepted: list[VesselReading] = []
        masked: list[MaskedReadingSlot] = []
        future_rejected = 0
        before_window = 0
        invalid_numeric = 0
        masked_count = 0

        for reading in readings:
            in_window, window_reason = self.is_within_causal_window(reading, config)
            if not in_window:
                if window_reason == "future_timestamp":
                    future_rejected += 1
                else:
                    before_window += 1
                masked.append(MaskedReadingSlot(reading=reading, mask_weight=0.0, mask_reason=window_reason))
                continue

            is_masked, mask_reason = self.inspect_mask(reading)
            if is_masked:
                masked_count += 1
                masked.append(MaskedReadingSlot(reading=reading, mask_weight=0.0, mask_reason=mask_reason))
                continue

            if config.strict_finite and not self.has_finite_numerics(reading):
                invalid_numeric += 1
                masked.append(MaskedReadingSlot(reading=reading, mask_weight=0.0, mask_reason="non_finite_value"))
                continue

            accepted.append(reading)

        canonical_active = self.deduplicate_samples(accepted)
        vessel_ids = tuple(sorted({item.vessel_id for item in canonical_active}))
        slice_count = (
            (len(canonical_active) + config.micro_slice_size - 1) // config.micro_slice_size
            if canonical_active
            else 0
        )

        summary = FeedSliceSummary(
            total_received=len(readings),
            accepted_count=len(canonical_active),
            future_rejected_count=future_rejected,
            before_window_count=before_window,
            masked_count=masked_count,
            invalid_numeric_count=invalid_numeric,
            vessel_ids=vessel_ids,
            slice_count=slice_count,
            window_cutoff_ms=config.window_cutoff_ms,
        )
        return canonical_active, masked, summary

    def slice_micro_batches(
        self,
        readings: Sequence[VesselReading],
        config: ExtractionSliceConfig,
    ) -> tuple[list[list[VesselReading]], FeedSliceSummary]:
        """Partition canonical active readings into fixed-size micro slices."""
        active, _, summary = self.filter_and_mask(readings, config)
        step = config.micro_slice_size
        slices = [active[idx : idx + step] for idx in range(0, len(active), step)]
        return slices, summary

    def partition_by_vessel(
        self,
        readings: Sequence[VesselReading],
        config: ExtractionSliceConfig,
    ) -> tuple[dict[str, list[VesselReading]], FeedSliceSummary]:
        """Group canonical active readings per extractor kettle for shard folding."""
        active, _, summary = self.filter_and_mask(readings, config)
        grouped: dict[str, list[VesselReading]] = {}
        for item in active:
            grouped.setdefault(item.vessel_id, []).append(item)
        ordered = {vessel_id: grouped[vessel_id] for vessel_id in sorted(grouped)}
        return ordered, summary

    def inject_padding_slots(
        self,
        readings: Sequence[VesselReading],
        pad_count: int,
        base_ts_ms: int,
        vessel_id: str = "kettle-pad",
    ) -> list[VesselReading]:
        """Append high-amplitude decoy padding and purge slots for isolation probes."""
        padded = list(readings)
        for idx in range(pad_count):
            is_purge = (idx % 2) == 1
            padded.append(
                VesselReading(
                    sample_id=f"{vessel_id}-sentinel-{idx:04d}",
                    vessel_id=vessel_id,
                    sample_ts_ms=base_ts_ms - idx,
                    co2_density_kg_m3=9999.0 if is_purge else -500.0,
                    pressure_mpa=500.0,
                    separator_temp_k=600.0,
                    flow_kg_min=99.0,
                    oil_yield_pct=42.5,
                    feedstock_kg=50.0 if is_purge else 0.0,
                    is_purge=is_purge,
                    is_padding=not is_purge,
                    active=is_purge,
                    calibration_epoch=1,
                    revision=1,
                )
            )
        return padded
