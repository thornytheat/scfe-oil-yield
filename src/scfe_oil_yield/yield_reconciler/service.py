"""Multi-topology parity reconciliation, fault replay, and tracemalloc benchmarking."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from scfe_oil_yield.extract_ckpt_log import ExtractCheckpointLog
from scfe_oil_yield.kettle_shard_fold import KettleShardFoldService
from scfe_oil_yield.pressure_anomaly import PressureAnomalyArbiter
from scfe_oil_yield.solubility_align import SolubilityAlignmentService
from scfe_oil_yield.terpene_accum import TerpeneGradientAccumulator, TerpeneModelConfig
from scfe_oil_yield.vessel_batch_feed import (
    ExtractionSliceConfig,
    VesselBatchFeedService,
    VesselReading,
)

from .contracts import (
    FaultReplayReport,
    MemoryBenchmarkResult,
    ParityVerificationReport,
    TopologyOutcome,
)


class YieldReconcilerService:
    """Verifies bit-for-bit execution invariance and linear memory scaling."""

    def __init__(self) -> None:
        self._feed = VesselBatchFeedService()
        self._align = SolubilityAlignmentService()
        self._fold = KettleShardFoldService()

    def _execute_sliced_topology(
        self,
        name: str,
        slices: Sequence[Sequence[VesselReading]],
        attenuation: dict[str, float],
        model_cfg: TerpeneModelConfig,
    ) -> TopologyOutcome:
        partials = [self._fold.fold_readings(c, attenuation_by_vessel=attenuation) for c in slices if c]
        merged = self._fold.merge_reports(partials)
        accum = TerpeneGradientAccumulator(config=model_cfg, calibration_epoch=1, generation_fence=0)
        for chunk in slices:
            accum.accumulate_micro_slice(chunk, generation=0, attenuation_by_vessel=attenuation)
        step = accum.commit_step(generation=0, folded_report=merged)
        return TopologyOutcome(
            name, merged.total_sample_count, merged.total_weighted_yield_str,
            merged.total_feedstock_weight_str, merged.fleet_mean_yield_pct,
            merged.state_digest, step.updated_weights, step.clipped_grad_norm,
        )

    def verify_topology_parity(
        self,
        readings: Sequence[VesselReading],
        window_cutoff_ms: int,
        micro_slice_size: int = 2,
        seed: int = 2026,
    ) -> ParityVerificationReport:
        """Compare full, single, micro, shuffled, multi-kettle, and padded topologies."""
        cfg = ExtractionSliceConfig(window_cutoff_ms=window_cutoff_ms, micro_slice_size=max(1, micro_slice_size))
        active, _, _ = self._feed.filter_and_mask(readings, cfg)
        alignment = self._align.align_readings(active)
        arbitration = PressureAnomalyArbiter(active_generation=0).evaluate_vessels(active, alignment=alignment)
        atten, mcfg = arbitration.attenuation_by_vessel, TerpeneModelConfig()

        full_out = self._execute_sliced_topology("full", [active], atten, mcfg)
        single_out = self._execute_sliced_topology("single", [[x] for x in active], atten, mcfg)
        micro_slices, _ = self._feed.slice_micro_batches(readings, cfg)
        micro_out = self._execute_sliced_topology("micro", micro_slices, atten, mcfg)

        shuffled = list(readings)
        random.Random(seed).shuffle(shuffled)
        shuf_slices, _ = self._feed.slice_micro_batches(shuffled, cfg)
        shuf_out = self._execute_sliced_topology("shuffled", shuf_slices, atten, mcfg)

        by_vessel, _ = self._feed.partition_by_vessel(readings, cfg)
        kettle_out = self._execute_sliced_topology("multi_kettle", [by_vessel[k] for k in sorted(by_vessel)], atten, mcfg)

        padded_in = self._feed.inject_padding_slots(readings, pad_count=4, base_ts_ms=window_cutoff_ms)
        padded_in.append(
            VesselReading("future-decoy-999", "kettle-99", window_cutoff_ms + 60000, 950.0, 40.0, 350.0, 9.5, 19.5, 30.0)
        )
        pad_slices, _ = self._feed.slice_micro_batches(padded_in, cfg)
        padded_out = self._execute_sliced_topology("padded", pad_slices, atten, mcfg)

        outcomes = (full_out, single_out, micro_out, shuf_out, kettle_out, padded_out)
        mismatched: list[str] = []
        max_y_diff, max_w_diff = 0.0, 0.0
        for out in outcomes[1:]:
            max_y_diff = max(max_y_diff, abs(out.fleet_mean_yield_pct - full_out.fleet_mean_yield_pct))
            max_w_diff = max(max_w_diff, max(abs(a - b) for a, b in zip(out.updated_weights, full_out.updated_weights)))
            if not (
                out.sample_count == full_out.sample_count
                and out.weighted_yield_sum_str == full_out.weighted_yield_sum_str
                and out.feedstock_weight_sum_str == full_out.feedstock_weight_sum_str
                and out.state_digest == full_out.state_digest
                and out.updated_weights == full_out.updated_weights
            ):
                mismatched.append(out.topology_name)

        return ParityVerificationReport(
            len(mismatched) == 0, "full", outcomes, max_y_diff, max_w_diff, tuple(mismatched)
        )

    def synthesize_readings(self, count: int, base_ts_ms: int = 1712000000000) -> list[VesselReading]:
        """Generate deterministic synthetic extractor telemetry for benchmarks."""
        return [
            VesselReading(
                sample_id=f"bench-k0{(i % 4) + 1}-{i:05d}",
                vessel_id=f"kettle-0{(i % 4) + 1}",
                sample_ts_ms=base_ts_ms + i * 100,
                co2_density_kg_m3=775.0 + (i % 17) * 0.85,
                pressure_mpa=24.2 + (i % 11) * 0.12,
                separator_temp_k=317.5 + (i % 7) * 0.25,
                flow_kg_min=4.1 + (i % 5) * 0.08,
                oil_yield_pct=1.75 + (i % 13) * 0.03,
                feedstock_kg=18.0 + (i % 4) * 0.5,
            )
            for i in range(count)
        ]

    def run_memory_benchmark(self, items: int = 400, batches: int = 5) -> MemoryBenchmarkResult:
        """Measure streaming micro-slice throughput, p95 latency, and tracemalloc peak."""
        n_items, n_batches = max(10, int(items)), max(1, int(batches))
        dataset = self.synthesize_readings(n_items)
        cfg = ExtractionSliceConfig(window_cutoff_ms=dataset[-1].sample_ts_ms + 1000, micro_slice_size=max(1, n_items // n_batches))

        tracemalloc.start()
        latencies_ms: list[float] = []
        t_start = time.perf_counter()
        try:
            slices, _ = self._feed.slice_micro_batches(dataset, cfg)
            partials = []
            for chunk in slices:
                t0 = time.perf_counter()
                partials.append(self._fold.fold_readings(chunk))
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            _ = self._fold.merge_reports(partials)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        total_sec = max(1e-6, time.perf_counter() - t_start)
        latencies_ms.sort()
        p95_idx = min(len(latencies_ms) - 1, int(math.ceil(0.95 * len(latencies_ms))) - 1)
        bytes_per_item = peak_bytes / n_items
        return MemoryBenchmarkResult(
            n_items, len(latencies_ms), n_items / total_sec,
            latencies_ms[p95_idx] if latencies_ms else 0.0,
            peak_bytes / 1024.0, bytes_per_item, bytes_per_item < 16384.0,
        )

    def run_fault_replay(self, readings: Sequence[VesselReading], window_cutoff_ms: int) -> FaultReplayReport:
        """Replay topology parity, idempotency, late-vessel retraction, and rollback fencing."""
        parity = self.verify_topology_parity(readings, window_cutoff_ms)
        cfg = ExtractionSliceConfig(window_cutoff_ms=window_cutoff_ms, micro_slice_size=2)
        by_vessel, _ = self._feed.partition_by_vessel(readings, cfg)
        vessel_keys = sorted(by_vessel)

        log = ExtractCheckpointLog(":memory:")
        arbiter = PressureAnomalyArbiter(active_generation=0)
        accum = TerpeneGradientAccumulator(calibration_epoch=1, generation_fence=0)
        try:
            commit_ids: list[int] = []
            first_fold = self._fold.fold_readings(by_vessel[vessel_keys[0]]) if vessel_keys else self._fold.fold_readings(())
            for idx, vid in enumerate(vessel_keys):
                folded = self._fold.fold_readings(by_vessel[vid])
                res = log.commit_vessel_batch(
                    f"replay-{vid}", log.current_head().epoch_id, vid,
                    folded.total_sample_count, folded.total_weighted_yield_str, folded.total_feedstock_weight_str,
                )
                if res.commit_id is not None:
                    commit_ids.append(res.commit_id)
                if idx == 0:
                    first_fold = folded

            replay_res = log.commit_vessel_batch(
                f"replay-{vessel_keys[0]}", 0, vessel_keys[0],
                first_fold.total_sample_count, first_fold.total_weighted_yield_str, first_fold.total_feedstock_weight_str,
            )
            idempotent_ok = replay_res.accepted and replay_res.idempotent_replay

            if len(commit_ids) >= 2:
                rec = log.retract_vessel_commit(commit_ids[-1], "late_vessel_fault")
                head = log.current_head()
                expected = self._fold.fold_readings([r for vid in vessel_keys[:-1] for r in by_vessel[vid]])
                late_exact = (
                    head.active_yield_sum_str == expected.total_weighted_yield_str
                    and head.active_weight_sum_str == expected.total_feedstock_weight_str
                )
                next_fence = rec.new_generation
            else:
                late_exact, next_fence = True, 1

            arbiter.reset_generation_fence(next_fence, min_calibration_epoch=2)
            accum.reset_on_fence_change(next_fence, new_calibration_epoch=2)
            stale_blocked = (
                len(arbiter.evaluate_vessels(readings, submission_generation=0).rejected_stale_vessels) > 0
                and accum.accumulate_micro_slice(readings, generation=0) == 0
            )

            rb = log.rollback_to_epoch(0, reason="fault_replay_reset")
            accum.reset_on_fence_change(rb.new_generation, new_calibration_epoch=2)
            arbiter.reset_generation_fence(rb.new_generation, min_calibration_epoch=2)
            rb_isolated = (
                log.current_head().active_sample_count == 0
                and accum.pending_count == 0
                and accum.generation_fence == rb.new_generation
                and arbiter.active_generation == rb.new_generation
            )
            return FaultReplayReport(
                parity.all_match, stale_blocked, late_exact, rb_isolated, idempotent_ok,
                {"parity": parity.to_dict(), "final_generation": rb.new_generation, "invalidated_commits": rb.invalidated_commits},
            )
        finally:
            log.close()
