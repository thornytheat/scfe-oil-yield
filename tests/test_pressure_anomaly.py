"""Unit tests for pressure_anomaly surge quarantine and revision fencing."""

from __future__ import annotations

import math
import unittest

from scfe_oil_yield.pressure_anomaly import AnomalyPolicy, PressureAnomalyArbiter
from scfe_oil_yield.vessel_batch_feed import VesselReading


def _mk(
    sample_id: str,
    vessel_id: str,
    pressure: float,
    temp: float,
    epoch: int = 1,
    revision: int = 1,
) -> VesselReading:
    return VesselReading(
        sample_id=sample_id,
        vessel_id=vessel_id,
        sample_ts_ms=3000,
        co2_density_kg_m3=780.0,
        pressure_mpa=pressure,
        separator_temp_k=temp,
        flow_kg_min=4.2,
        oil_yield_pct=1.85,
        feedstock_kg=18.5,
        calibration_epoch=epoch,
        revision=revision,
    )


class TestPressureAnomaly(unittest.TestCase):
    def test_outlier_separator_surge_vessel_is_quarantined(self) -> None:
        arbiter = PressureAnomalyArbiter(policy=AnomalyPolicy(quarantine_threshold=4.5))
        readings = [
            _mk("s1", "kettle-01", 24.8, 318.0),
            _mk("s2", "kettle-02", 25.0, 318.2),
            _mk("s3", "kettle-03", 24.9, 318.1),
            _mk("s4", "kettle-04", 25.1, 318.3),
            _mk("surge", "kettle-05", 49.5, 355.0),
        ]
        report = arbiter.evaluate_vessels(readings)
        self.assertIn("kettle-05", report.quarantined_vessels)
        self.assertEqual(report.attenuation_by_vessel["kettle-05"], 0.0)
        self.assertEqual(report.attenuation_by_vessel["kettle-01"], 1.0)

    def test_moderate_deviation_is_attenuated_within_bounds(self) -> None:
        arbiter = PressureAnomalyArbiter(
            policy=AnomalyPolicy(
                attenuate_threshold=2.0,
                quarantine_threshold=10.0,
                min_attenuated_weight=0.2,
            )
        )
        readings = [
            _mk("s1", "kettle-01", 24.8, 318.0),
            _mk("s2", "kettle-02", 25.0, 318.2),
            _mk("s3", "kettle-03", 25.2, 318.4),
            _mk("s4", "kettle-04", 25.0, 318.2),
            _mk("warn", "kettle-05", 26.2, 319.4),
        ]
        report = arbiter.evaluate_vessels(readings)
        factor = report.attenuation_by_vessel["kettle-05"]
        self.assertGreaterEqual(factor, 0.2)
        self.assertLess(factor, 1.0)

    def test_extreme_raw_scores_normalize_without_overflow_or_underflow(self) -> None:
        arbiter = PressureAnomalyArbiter()
        hi = arbiter.normalize_extreme_scores({"k1": 1500.0, "k2": 1502.0, "k3": 1498.0})
        self.assertTrue(all(math.isfinite(v) for v in hi.values()))
        self.assertAlmostEqual(sum(hi.values()), 1.0, places=12)

        lo = arbiter.normalize_extreme_scores({"k1": -1500.0, "k2": -3500.0, "k3": -1500.0})
        self.assertTrue(all(math.isfinite(v) for v in lo.values()))
        self.assertAlmostEqual(lo["k1"], 0.5, places=12)
        self.assertEqual(lo["k2"], 0.0)

    def test_stale_revision_is_rejected_after_newer_watermark(self) -> None:
        arbiter = PressureAnomalyArbiter()
        arbiter.evaluate_vessels([_mk("a", "kettle-01", 25.0, 318.0, revision=4)])
        rep = arbiter.evaluate_vessels([_mk("b", "kettle-01", 25.0, 318.0, revision=2)])
        self.assertIn("kettle-01", rep.rejected_stale_vessels)
        self.assertEqual(rep.attenuation_by_vessel["kettle-01"], 0.0)

    def test_stale_generation_fence_blocks_entire_submission(self) -> None:
        arbiter = PressureAnomalyArbiter(active_generation=3)
        rep = arbiter.evaluate_vessels(
            [_mk("a", "kettle-01", 25.0, 318.0)],
            submission_generation=2,
        )
        self.assertEqual(rep.rejected_stale_vessels, ("kettle-01",))
        self.assertEqual(rep.attenuation_by_vessel["kettle-01"], 0.0)

    def test_reset_generation_fence_advances_epoch_and_clears_watermarks(self) -> None:
        arbiter = PressureAnomalyArbiter(active_generation=1)
        arbiter.evaluate_vessels([_mk("a", "kettle-01", 25.0, 318.0, revision=5)])
        arbiter.reset_generation_fence(new_generation=2, min_calibration_epoch=3)
        rep_stale_epoch = arbiter.evaluate_vessels(
            [_mk("b", "kettle-01", 25.0, 318.0, epoch=2, revision=1)],
            submission_generation=2,
        )
        self.assertIn("kettle-01", rep_stale_epoch.rejected_stale_vessels)
        rep_fresh = arbiter.evaluate_vessels(
            [_mk("c", "kettle-01", 25.0, 318.0, epoch=3, revision=1)],
            submission_generation=2,
        )
        self.assertEqual(rep_fresh.attenuation_by_vessel["kettle-01"], 1.0)


if __name__ == "__main__":
    unittest.main()
