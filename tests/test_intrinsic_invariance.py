"""Unit tests for shard-invariant intrinsic confidence factors and arbitration."""

from __future__ import annotations

from decimal import Decimal
import unittest

from scfe_oil_yield.pressure_anomaly import AnomalyPolicy, PressureAnomalyArbiter
from scfe_oil_yield.solubility_align import SolubilityAlignmentService
from scfe_oil_yield.vessel_batch_feed import VesselReading


def _mk(sample_id: str, vessel: str, pressure: float = 25.0, temp: float = 318.0) -> VesselReading:
    return VesselReading(
        sample_id=sample_id,
        vessel_id=vessel,
        sample_ts_ms=1000,
        co2_density_kg_m3=780.0,
        pressure_mpa=pressure,
        separator_temp_k=temp,
        flow_kg_min=4.2,
        oil_yield_pct=1.85,
        feedstock_kg=18.5,
    )


class TestIntrinsicConfidence(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SolubilityAlignmentService()

    def test_factor_is_independent_of_sibling_readings(self) -> None:
        readings = [_mk(f"s{i}", f"kettle-0{i}") for i in range(1, 6)]
        full = self.svc.intrinsic_confidence_factors(readings)
        for shard in (readings[:1], readings[:2], readings[3:], list(reversed(readings))):
            partial = self.svc.intrinsic_confidence_factors(shard)
            for reading in shard:
                self.assertEqual(partial[reading.sample_id], full[reading.sample_id])

    def test_factor_bounded_between_zero_and_one_and_finite(self) -> None:
        extreme = _mk("x", "kettle-09", pressure=200.0, temp=900.0)
        factor = self.svc.intrinsic_confidence_factor(extreme)
        self.assertIsInstance(factor, Decimal)
        self.assertGreaterEqual(factor, Decimal(0))
        self.assertLessEqual(factor, Decimal(1))

        nominal = _mk("n", "kettle-01")
        self.assertGreater(self.svc.intrinsic_confidence_factor(nominal), factor)

    def test_factor_quantization_keeps_tree_reduction_associative(self) -> None:
        readings = [
            VesselReading(
                sample_id=f"a{i}", vessel_id="kettle-01", sample_ts_ms=1000 + i,
                co2_density_kg_m3=775.0 + i, pressure_mpa=24.0 + 0.1 * i,
                separator_temp_k=317.0 + 0.1 * i, flow_kg_min=4.0 + 0.05 * i,
                oil_yield_pct=1.7 + 0.02 * i, feedstock_kg=18.0 + 0.1 * i,
            )
            for i in range(8)
        ]
        factors = self.svc.intrinsic_confidence_factors(readings)
        weighted = [
            Decimal(repr(r.feedstock_kg)) * factors[r.sample_id] for r in readings
        ]
        full_sum = sum(weighted, Decimal(0))
        shard_sum = sum(weighted[:3], Decimal(0)) + sum(weighted[3:], Decimal(0))
        self.assertEqual(full_sum, shard_sum)


class TestIntrinsicArbitration(unittest.TestCase):
    def test_verdict_is_invariant_to_fleet_composition(self) -> None:
        normal = [_mk(f"n{i}", f"kettle-0{i}") for i in range(1, 5)]
        surge = _mk("surge", "kettle-09", pressure=49.5, temp=355.0)

        arbiter_full = PressureAnomalyArbiter(
            policy=AnomalyPolicy(quarantine_threshold=4.5)
        )
        full = arbiter_full.evaluate_vessels_intrinsic([*normal, surge])

        arbiter_shard = PressureAnomalyArbiter(
            policy=AnomalyPolicy(quarantine_threshold=4.5)
        )
        shard = arbiter_shard.evaluate_vessels_intrinsic([surge])

        self.assertIn("kettle-09", full.quarantined_vessels)
        self.assertIn("kettle-09", shard.quarantined_vessels)
        self.assertEqual(
            full.attenuation_by_vessel["kettle-09"],
            shard.attenuation_by_vessel["kettle-09"],
        )
        for vid in (f"kettle-0{i}" for i in range(1, 5)):
            self.assertEqual(full.attenuation_by_vessel[vid], 1.0)

    def test_intrinsic_and_fleet_relative_methods_coexist(self) -> None:
        readings = [
            _mk("s1", "kettle-01", 24.8, 318.0),
            _mk("s2", "kettle-02", 25.0, 318.2),
            _mk("s3", "kettle-03", 25.2, 318.4),
        ]
        arbiter = PressureAnomalyArbiter()
        intrinsic = arbiter.evaluate_vessels_intrinsic(readings)
        relative = arbiter.evaluate_vessels(readings)
        self.assertEqual(
            set(intrinsic.attenuation_by_vessel),
            set(relative.attenuation_by_vessel),
        )
        self.assertTrue(all(v == 1.0 for v in intrinsic.attenuation_by_vessel.values()))


if __name__ == "__main__":
    unittest.main()
