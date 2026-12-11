"""Unit tests for vessel_batch_feed causal slicing and mask isolation."""

from __future__ import annotations

import math
import unittest

from scfe_oil_yield.vessel_batch_feed import (
    ExtractionSliceConfig,
    VesselBatchFeedService,
    VesselReading,
)


def _reading(
    sample_id: str,
    vessel_id: str = "kettle-01",
    ts: int = 1000,
    yield_pct: float = 1.85,
    feedstock_kg: float = 18.0,
    is_purge: bool = False,
    is_padding: bool = False,
    active: bool = True,
    revision: int = 1,
    pressure: float = 24.5,
) -> VesselReading:
    return VesselReading(
        sample_id=sample_id,
        vessel_id=vessel_id,
        sample_ts_ms=ts,
        co2_density_kg_m3=780.0,
        pressure_mpa=pressure,
        separator_temp_k=318.0,
        flow_kg_min=4.2,
        oil_yield_pct=yield_pct,
        feedstock_kg=feedstock_kg,
        is_purge=is_purge,
        is_padding=is_padding,
        active=active,
        revision=revision,
    )


class TestVesselBatchFeed(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = VesselBatchFeedService()

    def test_causal_cutoff_rejects_future_timestamps(self) -> None:
        readings = [
            _reading("s1", ts=1000),
            _reading("s2", ts=2000),
            _reading("s3-future", ts=2001, yield_pct=9.9),
        ]
        cfg = ExtractionSliceConfig(window_cutoff_ms=2000, micro_slice_size=2)
        active, masked, summary = self.svc.filter_and_mask(readings, cfg)
        self.assertEqual([r.sample_id for r in active], ["s1", "s2"])
        self.assertEqual(summary.future_rejected_count, 1)
        self.assertEqual(masked[0].mask_reason, "future_timestamp")
        self.assertEqual(masked[0].mask_weight, 0.0)

    def test_window_lower_bound_filters_expired_cycles(self) -> None:
        readings = [_reading("old", ts=500), _reading("cur", ts=1500)]
        cfg = ExtractionSliceConfig(window_cutoff_ms=2000, window_start_ms=1000)
        active, _, summary = self.svc.filter_and_mask(readings, cfg)
        self.assertEqual([r.sample_id for r in active], ["cur"])
        self.assertEqual(summary.before_window_count, 1)

    def test_purge_padding_and_inactive_slots_are_zero_weighted(self) -> None:
        readings = [
            _reading("ok", ts=1000),
            _reading("pad", ts=1000, is_padding=True, yield_pct=50.0),
            _reading("purge", ts=1000, is_purge=True, yield_pct=40.0),
            _reading("off", ts=1000, active=False, yield_pct=30.0),
            _reading("zero-kg", ts=1000, feedstock_kg=0.0, yield_pct=20.0),
        ]
        cfg = ExtractionSliceConfig(window_cutoff_ms=2000)
        active, masked, summary = self.svc.filter_and_mask(readings, cfg)
        self.assertEqual(len(active), 1)
        self.assertEqual(summary.masked_count, 4)
        self.assertTrue(all(slot.mask_weight == 0.0 for slot in masked))

    def test_non_finite_telemetry_is_filtered_out(self) -> None:
        readings = [
            _reading("good", ts=1000),
            _reading("nan-p", ts=1000, pressure=math.nan),
            _reading("inf-p", ts=1000, pressure=math.inf),
        ]
        cfg = ExtractionSliceConfig(window_cutoff_ms=2000)
        active, _, summary = self.svc.filter_and_mask(readings, cfg)
        self.assertEqual([r.sample_id for r in active], ["good"])
        self.assertEqual(summary.invalid_numeric_count, 2)

    def test_canonical_ordering_and_revision_deduplication(self) -> None:
        readings = [
            _reading("b", vessel_id="kettle-02", ts=1200, revision=1, yield_pct=1.1),
            _reading("a", vessel_id="kettle-01", ts=1500, revision=1),
            _reading("b", vessel_id="kettle-02", ts=1200, revision=3, yield_pct=2.2),
        ]
        cfg = ExtractionSliceConfig(window_cutoff_ms=2000, micro_slice_size=1)
        slices, summary = self.svc.slice_micro_batches(readings, cfg)
        self.assertEqual(summary.accepted_count, 2)
        self.assertEqual(slices[0][0].sample_id, "a")
        self.assertEqual(slices[1][0].oil_yield_pct, 2.2)

    def test_partition_by_vessel_and_padding_injection(self) -> None:
        base = [_reading("k2", vessel_id="kettle-02", ts=1000), _reading("k1", vessel_id="kettle-01", ts=1000)]
        padded = self.svc.inject_padding_slots(base, pad_count=4, base_ts_ms=1000)
        cfg = ExtractionSliceConfig(window_cutoff_ms=1000)
        grouped, summary = self.svc.partition_by_vessel(padded, cfg)
        self.assertEqual(list(grouped.keys()), ["kettle-01", "kettle-02"])
        self.assertEqual(summary.masked_count, 4)


if __name__ == "__main__":
    unittest.main()
