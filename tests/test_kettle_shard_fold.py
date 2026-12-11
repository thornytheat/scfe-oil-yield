"""Unit tests for kettle_shard_fold exact Decimal pairwise tree reduction."""

from __future__ import annotations

from decimal import Decimal
import random
import unittest

from scfe_oil_yield.kettle_shard_fold import KettleShardFoldService
from scfe_oil_yield.vessel_batch_feed import VesselReading


def _sample(idx: int, vessel: str, yield_pct: float, weight: float) -> VesselReading:
    return VesselReading(
        sample_id=f"{vessel}-s{idx:03d}",
        vessel_id=vessel,
        sample_ts_ms=1000 + idx * 10,
        co2_density_kg_m3=782.0,
        pressure_mpa=24.8,
        separator_temp_k=318.0,
        flow_kg_min=4.2,
        oil_yield_pct=yield_pct,
        feedstock_kg=weight,
    )


class TestKettleShardFold(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = KettleShardFoldService()
        self.readings = [
            _sample(1, "kettle-01", 1.8421, 18.5),
            _sample(2, "kettle-01", 1.9053, 18.7),
            _sample(3, "kettle-02", 1.7987, 19.1),
            _sample(4, "kettle-02", 1.8749, 19.3),
            _sample(5, "kettle-03", 2.0113, 17.9),
            _sample(6, "kettle-03", 1.9647, 18.1),
        ]

    def test_single_micro_full_shuffled_exact_invariance(self) -> None:
        full = self.svc.fold_readings(self.readings)
        single = self.svc.merge_reports([self.svc.fold_readings([r]) for r in self.readings])
        micro = self.svc.merge_reports(
            [self.svc.fold_readings(self.readings[i : i + 2]) for i in range(0, len(self.readings), 2)]
        )
        shuffled_list = list(self.readings)
        random.Random(7).shuffle(shuffled_list)
        shuffled = self.svc.fold_readings(shuffled_list)

        for other in (single, micro, shuffled):
            self.assertEqual(other.total_weighted_yield_str, full.total_weighted_yield_str)
            self.assertEqual(other.total_feedstock_weight_str, full.total_feedstock_weight_str)
            self.assertEqual(other.fleet_mean_yield_pct, full.fleet_mean_yield_pct)
            self.assertEqual(other.state_digest, full.state_digest)

    def test_multi_kettle_partition_merge_matches_full(self) -> None:
        full = self.svc.fold_readings(self.readings)
        by_vessel = {}
        for r in self.readings:
            by_vessel.setdefault(r.vessel_id, []).append(r)
        partials = [self.svc.fold_readings(by_vessel[k]) for k in reversed(sorted(by_vessel))]
        merged = self.svc.merge_reports(partials)
        self.assertEqual(merged.state_digest, full.state_digest)
        self.assertEqual(merged.total_weighted_yield_str, full.total_weighted_yield_str)

    def test_padding_and_purge_readings_contribute_exact_zero(self) -> None:
        full = self.svc.fold_readings(self.readings)
        extra = list(self.readings) + [
            VesselReading(
                sample_id="pad-x",
                vessel_id="kettle-09",
                sample_ts_ms=1001,
                co2_density_kg_m3=900.0,
                pressure_mpa=30.0,
                separator_temp_k=320.0,
                flow_kg_min=5.0,
                oil_yield_pct=99.9,
                feedstock_kg=100.0,
                is_padding=True,
                active=True,
            )
        ]
        padded = self.svc.fold_readings(extra)
        self.assertEqual(padded.state_digest, full.state_digest)

    def test_exact_late_vessel_retraction_restores_remaining_kettles(self) -> None:
        full = self.svc.fold_readings(self.readings)
        retracted = self.svc.retract_vessel(
            full,
            vessel_id="kettle-03",
            retracted_sample_ids=("kettle-03-s005", "kettle-03-s006"),
        )
        expected = self.svc.fold_readings([r for r in self.readings if r.vessel_id != "kettle-03"])
        self.assertEqual(retracted.total_weighted_yield_str, expected.total_weighted_yield_str)
        self.assertEqual(retracted.total_feedstock_weight_str, expected.total_feedstock_weight_str)
        self.assertEqual(retracted.state_digest, expected.state_digest)

    def test_attenuation_factor_quarantines_vessel_cleanly(self) -> None:
        folded = self.svc.fold_readings(
            self.readings,
            attenuation_by_vessel={"kettle-01": 1.0, "kettle-02": 1.0, "kettle-03": 0.0},
        )
        expected = self.svc.fold_readings([r for r in self.readings if r.vessel_id != "kettle-03"])
        self.assertEqual(folded.total_weighted_yield_str, expected.total_weighted_yield_str)
        self.assertEqual(folded.total_feedstock_weight_str, expected.total_feedstock_weight_str)

    def test_pairwise_tree_sum_preserves_extreme_precision_mix(self) -> None:
        vals = [Decimal("1e16"), Decimal("0.1"), Decimal("-1e16"), Decimal("0.2")]
        self.assertEqual(self.svc.pairwise_tree_sum(vals), Decimal("0.3"))


if __name__ == "__main__":
    unittest.main()
