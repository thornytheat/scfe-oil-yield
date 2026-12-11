"""Unit tests for terpene_accum micro-slice gradient accumulation and fencing."""

from __future__ import annotations

import unittest

from scfe_oil_yield.terpene_accum import TerpeneGradientAccumulator, TerpeneModelConfig
from scfe_oil_yield.vessel_batch_feed import VesselReading


def _mk(idx: int, epoch: int = 1, yield_pct: float = 2.1, pressure: float = 26.0) -> VesselReading:
    return VesselReading(
        sample_id=f"t-{idx:02d}",
        vessel_id=f"kettle-0{(idx % 2) + 1}",
        sample_ts_ms=2000 + idx * 10,
        co2_density_kg_m3=780.0 + idx * 3.0,
        pressure_mpa=pressure + idx * 0.4,
        separator_temp_k=318.0 + idx * 0.2,
        flow_kg_min=4.1 + idx * 0.1,
        oil_yield_pct=yield_pct + idx * 0.05,
        feedstock_kg=18.5,
        calibration_epoch=epoch,
    )


class TestTerpeneAccum(unittest.TestCase):
    def test_micro_slice_accumulation_matches_full_batch_exactly(self) -> None:
        readings = [_mk(i) for i in range(6)]
        cfg = TerpeneModelConfig(learning_rate=0.04, l2_clip_norm=0.5, cycle_decay=0.9)

        acc_full = TerpeneGradientAccumulator(config=cfg, calibration_epoch=1, generation_fence=0)
        acc_full.accumulate_micro_slice(readings, generation=0)
        res_full = acc_full.commit_step(generation=0)

        acc_micro = TerpeneGradientAccumulator(config=cfg, calibration_epoch=1, generation_fence=0)
        for idx in range(0, len(readings), 2):
            acc_micro.accumulate_micro_slice(readings[idx : idx + 2], generation=0)
        res_micro = acc_micro.commit_step(generation=0)

        self.assertEqual(res_micro.updated_weights, res_full.updated_weights)
        self.assertEqual(res_micro.mean_gradient, res_full.mean_gradient)
        self.assertEqual(res_micro.clipped_grad_norm, res_full.clipped_grad_norm)

    def test_l2_norm_clipping_caps_large_gradients(self) -> None:
        readings = [_mk(1, yield_pct=120.0, pressure=45.0)]
        cfg = TerpeneModelConfig(learning_rate=0.05, l2_clip_norm=0.25)
        acc = TerpeneGradientAccumulator(config=cfg, calibration_epoch=1, generation_fence=0)
        acc.accumulate_micro_slice(readings, generation=0)
        res = acc.commit_step(generation=0)
        self.assertTrue(res.was_clipped)
        self.assertAlmostEqual(res.clipped_grad_norm, 0.25, places=12)

    def test_cycle_decay_reduces_effective_learning_rate(self) -> None:
        cfg = TerpeneModelConfig(learning_rate=0.1, cycle_decay=0.8)
        acc = TerpeneGradientAccumulator(config=cfg, calibration_epoch=1, generation_fence=0)
        acc.accumulate_micro_slice([_mk(1)], generation=0)
        step1 = acc.commit_step(generation=0)
        acc.accumulate_micro_slice([_mk(2)], generation=0)
        step2 = acc.commit_step(generation=0)
        self.assertAlmostEqual(step1.effective_lr, 0.1, places=12)
        self.assertAlmostEqual(step2.effective_lr, 0.08, places=12)

    def test_stale_calibration_epoch_and_generation_are_fenced_out(self) -> None:
        acc = TerpeneGradientAccumulator(calibration_epoch=3, generation_fence=5)
        stale_gen_added = acc.accumulate_micro_slice([_mk(1, epoch=3)], generation=4)
        stale_ep_added = acc.accumulate_micro_slice([_mk(2, epoch=2)], generation=5)
        self.assertEqual(stale_gen_added, 0)
        self.assertEqual(stale_ep_added, 0)
        with self.assertRaises(ValueError):
            acc.commit_step(generation=4)

    def test_reset_on_fence_change_clears_uncommitted_deltas(self) -> None:
        acc = TerpeneGradientAccumulator(calibration_epoch=1, generation_fence=0)
        initial_weights = acc.weights
        acc.accumulate_micro_slice([_mk(1), _mk(2)], generation=0)
        self.assertEqual(acc.pending_count, 2)
        acc.reset_on_fence_change(new_generation=2, new_calibration_epoch=2)
        self.assertEqual(acc.pending_count, 0)
        self.assertEqual(acc.generation_fence, 2)
        self.assertEqual(acc.weights, initial_weights)

    def test_quarantined_and_padding_items_do_not_enter_gradient_buffer(self) -> None:
        acc = TerpeneGradientAccumulator(calibration_epoch=1, generation_fence=0)
        pad = VesselReading(
            sample_id="pad-1",
            vessel_id="kettle-01",
            sample_ts_ms=2001,
            co2_density_kg_m3=999.0,
            pressure_mpa=99.0,
            separator_temp_k=400.0,
            flow_kg_min=9.0,
            oil_yield_pct=50.0,
            feedstock_kg=20.0,
            is_padding=True,
        )
        added = acc.accumulate_micro_slice(
            [_mk(1), pad],
            generation=0,
            attenuation_by_vessel={"kettle-01": 0.0, "kettle-02": 0.0},
        )
        self.assertEqual(added, 0)
        self.assertEqual(acc.pending_count, 0)


if __name__ == "__main__":
    unittest.main()
