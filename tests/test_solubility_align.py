"""Unit tests for solubility_align shifted moments and safe confidence weighting."""

from __future__ import annotations

import math
import unittest

from scfe_oil_yield.solubility_align import SolubilityAlignmentService
from scfe_oil_yield.vessel_batch_feed import VesselReading


def _mk(sample_id: str, density: float, pressure: float, temp: float, flow: float) -> VesselReading:
    return VesselReading(
        sample_id=sample_id,
        vessel_id="kettle-01",
        sample_ts_ms=1000,
        co2_density_kg_m3=density,
        pressure_mpa=pressure,
        separator_temp_k=temp,
        flow_kg_min=flow,
        oil_yield_pct=1.8,
        feedstock_kg=18.0,
    )


class TestSolubilityAlign(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SolubilityAlignmentService()

    def test_large_offset_catastrophic_cancellation_resistance(self) -> None:
        offset = 1e9
        base_vals = [1.0, 2.0, 3.0, 4.0]
        shifted_vals = [offset + v for v in base_vals]
        m_base = self.svc.compute_shifted_moment("pressure", base_vals)
        m_shifted = self.svc.compute_shifted_moment("pressure", shifted_vals)
        self.assertAlmostEqual(m_base.variance, 1.25, places=12)
        self.assertAlmostEqual(m_shifted.variance, 1.25, places=12)
        self.assertAlmostEqual(m_shifted.std, m_base.std, places=12)

    def test_empty_kettle_guard_returns_safe_defaults(self) -> None:
        res = self.svc.align_readings([])
        self.assertTrue(res.empty_kettle)
        self.assertEqual(res.total_active_count, 0)
        self.assertEqual(res.aligned_points, ())
        self.assertTrue(res.moments["pressure"].is_empty)

    def test_zero_variance_constant_channel_avoids_division_by_zero(self) -> None:
        readings = [
            _mk("c1", 780.0, 25.0, 318.0, 4.0),
            _mk("c2", 780.0, 25.0, 318.0, 4.0),
            _mk("c3", 780.0, 25.0, 318.0, 4.0),
        ]
        res = self.svc.align_readings(readings)
        self.assertTrue(res.moments["pressure"].is_constant)
        for pt in res.aligned_points:
            self.assertEqual(pt.z_pressure, 0.0)
            self.assertEqual(pt.z_density, 0.0)
            self.assertTrue(math.isfinite(pt.confidence_weight))
        self.assertAlmostEqual(sum(p.confidence_weight for p in res.aligned_points), 1.0, places=12)

    def test_extreme_logits_avoid_overflow_and_underflow_nan(self) -> None:
        high_w, max_hi, lp_hi = self.svc.safe_normalize_logits([1200.0, 1201.0, 1199.0])
        self.assertTrue(all(math.isfinite(w) for w in high_w))
        self.assertAlmostEqual(sum(high_w), 1.0, places=12)
        self.assertEqual(max_hi, 1201.0)
        self.assertTrue(math.isfinite(lp_hi))

        low_w, _, lp_lo = self.svc.safe_normalize_logits([-1200.0, -2500.0, -1200.0])
        self.assertTrue(all(math.isfinite(w) for w in low_w))
        self.assertAlmostEqual(low_w[0], 0.5, places=12)
        self.assertEqual(low_w[1], 0.0)
        self.assertTrue(math.isfinite(lp_lo))

    def test_merge_channel_moments_matches_full_shifted_moment(self) -> None:
        vals = [1e8 + 0.2, 1e8 + 0.5, 1e8 + 1.1, 1e8 + 1.8, 1e8 + 2.4]
        full = self.svc.compute_shifted_moment("density", vals)
        lhs = self.svc.compute_shifted_moment("density", vals[:2])
        rhs = self.svc.compute_shifted_moment("density", vals[2:])
        merged = self.svc.merge_channel_moments(lhs, rhs)
        self.assertAlmostEqual(merged.mean, full.mean, places=10)
        self.assertAlmostEqual(merged.variance, full.variance, places=10)

    def test_order_invariance_of_alignment_outputs(self) -> None:
        readings = [
            _mk("a", 770.0, 24.0, 317.0, 4.1),
            _mk("b", 785.0, 25.2, 318.5, 4.3),
            _mk("c", 792.0, 26.1, 319.2, 4.5),
        ]
        r1 = self.svc.align_readings(readings)
        r2 = self.svc.align_readings(list(reversed(readings)))
        self.assertEqual(r1.aligned_points, r2.aligned_points)
        self.assertEqual(r1.moments, r2.moments)


if __name__ == "__main__":
    unittest.main()
