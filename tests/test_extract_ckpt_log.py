"""Unit tests for extract_ckpt_log SQLite WAL optimistic commits and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import threading
import unittest

from scfe_oil_yield.extract_ckpt_log import ExtractCheckpointLog


class TestExtractCkptLog(unittest.TestCase):
    def test_optimistic_commit_advances_epoch_and_generation(self) -> None:
        log = ExtractCheckpointLog(":memory:")
        try:
            r1 = log.commit_vessel_batch("k1", 0, "kettle-01", 2, "36.5", "20.0", 0.12)
            self.assertTrue(r1.accepted)
            self.assertEqual(r1.epoch_id, 1)
            self.assertEqual(r1.generation, 1)

            stale = log.commit_vessel_batch("k2", 0, "kettle-02", 2, "18.0", "10.0")
            self.assertFalse(stale.accepted)
            self.assertIn("epoch_mismatch", stale.conflict_reason)
            self.assertEqual(log.current_head().active_yield_sum_str, "36.5")
        finally:
            log.close()

    def test_idempotent_key_replay_does_not_double_count(self) -> None:
        log = ExtractCheckpointLog(":memory:")
        try:
            r1 = log.commit_vessel_batch("idem-001", 0, "kettle-01", 3, "55.25", "30.0")
            r2 = log.commit_vessel_batch("idem-001", 0, "kettle-01", 3, "55.25", "30.0")
            self.assertTrue(r1.accepted)
            self.assertTrue(r2.accepted)
            self.assertTrue(r2.idempotent_replay)
            self.assertEqual(r1.commit_id, r2.commit_id)
            head = log.current_head()
            self.assertEqual(head.active_sample_count, 3)
            self.assertEqual(head.active_yield_sum_str, "55.25")
        finally:
            log.close()

    def test_late_vessel_retraction_restores_exact_decimal_totals(self) -> None:
        log = ExtractCheckpointLog(":memory:")
        try:
            log.commit_vessel_batch("c1", 0, "kettle-01", 2, "34.123456789012345", "18.5")
            c2 = log.commit_vessel_batch("c2", 1, "kettle-02", 2, "41.876543210987655", "21.5")
            assert c2.commit_id is not None
            audit = log.retract_vessel_commit(c2.commit_id, "late_separator_fault")
            head = log.current_head()
            self.assertEqual(head.active_yield_sum_str, "34.123456789012345")
            self.assertEqual(head.active_weight_sum_str, "18.5")
            self.assertEqual(head.active_sample_count, 2)
            self.assertEqual(audit.new_generation, 3)
            self.assertEqual(len(log.list_retractions()), 1)
        finally:
            log.close()

    def test_rollback_to_earlier_epoch_increments_generation_fence(self) -> None:
        log = ExtractCheckpointLog(":memory:")
        try:
            log.commit_vessel_batch("c1", 0, "kettle-01", 2, "30.0", "15.0")
            log.commit_vessel_batch("c2", 1, "kettle-02", 3, "45.0", "20.0")
            rb = log.rollback_to_epoch(1, reason="drift_recovery")
            self.assertEqual(rb.previous_epoch, 2)
            self.assertEqual(rb.target_epoch, 1)
            self.assertEqual(rb.invalidated_commits, 1)
            self.assertEqual(rb.new_generation, 3)
            head = log.current_head()
            self.assertEqual(head.epoch_id, 1)
            self.assertEqual(head.active_yield_sum_str, "30")
            self.assertEqual(log.current_generation(), 3)
        finally:
            log.close()

    def test_concurrent_file_wal_optimistic_race_allows_single_winner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = str(Path(tmp) / "scfe_wal.sqlite3")
            log = ExtractCheckpointLog(db_file)
            results: list[bool] = []
            lock = threading.Lock()
            barrier = threading.Barrier(4)

            def _worker(idx: int) -> None:
                barrier.wait()
                res = log.commit_vessel_batch(
                    idempotency_key=f"race-{idx}",
                    expected_epoch=0,
                    vessel_id=f"kettle-0{idx}",
                    sample_count=1,
                    yield_delta_str="10.0",
                    weight_delta_str="5.0",
                )
                with lock:
                    results.append(res.accepted)

            threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            log.close()
            self.assertEqual(results.count(True), 1)
            self.assertEqual(results.count(False), 3)

    def test_double_retraction_and_invalid_rollback_raise_errors(self) -> None:
        log = ExtractCheckpointLog(":memory:")
        try:
            c1 = log.commit_vessel_batch("c1", 0, "kettle-01", 1, "10.0", "5.0")
            assert c1.commit_id is not None
            log.retract_vessel_commit(c1.commit_id, "first")
            with self.assertRaises(ValueError):
                log.retract_vessel_commit(c1.commit_id, "second")
            with self.assertRaises(ValueError):
                log.rollback_to_epoch(99)
        finally:
            log.close()


if __name__ == "__main__":
    unittest.main()
