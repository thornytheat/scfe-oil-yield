"""Unit tests for yield_reconciler multi-topology parity and memory benchmarks."""

from __future__ import annotations

import unittest

from scfe_oil_yield.pipeline import ExtractionAlignmentPipeline
from scfe_oil_yield.yield_reconciler import YieldReconcilerService


class TestYieldReconciler(unittest.TestCase):
    def setUp(self) -> None:
        self.reconciler = YieldReconcilerService()
        self.dataset = self.reconciler.synthesize_readings(16)
        self.cutoff = self.dataset[-1].sample_ts_ms + 500

    def test_six_topology_parity_is_exact(self) -> None:
        report = self.reconciler.verify_topology_parity(
            self.dataset,
            window_cutoff_ms=self.cutoff,
            micro_slice_size=3,
        )
        self.assertTrue(report.all_match)
        self.assertEqual(report.mismatched_topologies, ())
        self.assertEqual(len(report.topologies), 6)
        self.assertEqual(report.max_yield_abs_diff, 0.0)
        self.assertEqual(report.max_weight_abs_diff, 0.0)

    def test_memory_benchmark_reports_positive_throughput_and_bounded_memory(self) -> None:
        bench = self.reconciler.run_memory_benchmark(items=200, batches=5)
        self.assertEqual(bench.items, 200)
        self.assertGreater(bench.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(bench.p95_ms, 0.0)
        self.assertGreater(bench.peak_memory_kb, 0.0)
        self.assertTrue(bench.bounded_linear_memory)

    def test_fault_replay_passes_all_invariants(self) -> None:
        fault = self.reconciler.run_fault_replay(
            self.dataset,
            window_cutoff_ms=self.cutoff,
        )
        self.assertTrue(fault.parity_passed)
        self.assertTrue(fault.stale_epoch_blocked)
        self.assertTrue(fault.late_retraction_exact)
        self.assertTrue(fault.rollback_isolated_accumulator)
        self.assertTrue(fault.idempotent_replay_verified)

    def test_pipeline_rollback_isolates_downstream_modules(self) -> None:
        pipe = ExtractionAlignmentPipeline(db_path=":memory:")
        try:
            r1 = pipe.submit_vessel_batch(
                readings=self.dataset[:8],
                window_cutoff_ms=self.cutoff,
                idempotency_key="p-001",
                expected_epoch=0,
            )
            self.assertTrue(r1["accepted"])
            r2 = pipe.submit_vessel_batch(
                readings=self.dataset[8:],
                window_cutoff_ms=self.cutoff,
                idempotency_key="p-002",
                expected_epoch=1,
            )
            self.assertTrue(r2["accepted"])
            old_gen = r2["generation"]

            rb = pipe.rollback_epoch(target_epoch=1, reason="verify_isolation")
            self.assertTrue(rb["rolled_back"])
            self.assertGreater(rb["new_generation"], old_gen)

            stale_submit = pipe.submit_vessel_batch(
                readings=self.dataset[8:],
                window_cutoff_ms=self.cutoff,
                idempotency_key="p-stale",
                expected_epoch=1,
                submission_generation=old_gen,
            )
            self.assertFalse(stale_submit["accepted"])
        finally:
            pipe.close()

    def test_pipeline_late_retraction_synchronizes_generation_fence(self) -> None:
        pipe = ExtractionAlignmentPipeline(db_path=":memory:")
        try:
            c1 = pipe.submit_vessel_batch(
                readings=self.dataset[:6],
                window_cutoff_ms=self.cutoff,
                idempotency_key="ret-01",
                expected_epoch=0,
            )
            c2 = pipe.submit_vessel_batch(
                readings=self.dataset[6:12],
                window_cutoff_ms=self.cutoff,
                idempotency_key="ret-02",
                expected_epoch=1,
            )
            ret = pipe.retract_commit(commit_id=int(c2["commit_id"]), reason="late_drift")
            self.assertTrue(ret["retracted"])
            self.assertEqual(
                ret["ledger_head"]["active_yield_sum_str"],
                c1["ledger_head"]["active_yield_sum_str"],
            )
            self.assertEqual(
                ret["downstream_generation_fence"],
                pipe.arbiter.active_generation,
            )
        finally:
            pipe.close()

    def test_parity_report_to_dict_contains_all_topology_names(self) -> None:
        report = self.reconciler.verify_topology_parity(self.dataset, self.cutoff)
        as_dict = report.to_dict()
        names = [t["topology_name"] for t in as_dict["topologies"]]
        self.assertEqual(
            names,
            ["full", "single", "micro", "shuffled", "multi_kettle", "padded"],
        )


if __name__ == "__main__":
    unittest.main()
