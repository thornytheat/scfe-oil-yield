"""Regression tests for exactly-once batch reporting, shard invariance, and restart replay."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest

from scfe_oil_yield.http_api import ExtractionAPIRouter, ROUTES_SPEC
from scfe_oil_yield.pipeline import ExtractionAlignmentPipeline
from scfe_oil_yield.vessel_batch_feed import VesselReading

SAMPLE_PATH = Path(__file__).resolve().parents[1] / "sample_data" / "citrus_vessel_02.json"


def _load_sample(pipe: ExtractionAlignmentPipeline) -> tuple[list[VesselReading], int]:
    payload = pipe.load_sample_payload(SAMPLE_PATH)
    return list(pipe.feed.parse_readings(payload)), int(payload["window_cutoff_ms"])


class TestShardInvariance(unittest.TestCase):
    def setUp(self) -> None:
        self.pipe = ExtractionAlignmentPipeline(db_path=":memory:")
        self.readings, self.cutoff = _load_sample(self.pipe)

    def tearDown(self) -> None:
        self.pipe.close()

    def test_split_batch_matches_full_batch_ledger_and_weights(self) -> None:
        full = self.pipe.submit_vessel_batch(
            readings=self.readings,
            window_cutoff_ms=self.cutoff,
            idempotency_key="full",
            expected_epoch=0,
        )

        for split in (
            self.readings[:2],
            [r for r in self.readings if r.vessel_id == "kettle-03"],
            list(reversed(self.readings)),
        ):
            pipe = ExtractionAlignmentPipeline(db_path=":memory:")
            try:
                remaining = [r for r in self.readings if r not in split]
                pipe.submit_vessel_batch(
                    readings=split, window_cutoff_ms=self.cutoff,
                    idempotency_key="piece-1", expected_epoch=0, batch_id="B",
                )
                pipe.submit_vessel_batch(
                    readings=remaining, window_cutoff_ms=self.cutoff,
                    idempotency_key="piece-2", expected_epoch=0, batch_id="B",
                )
                closed = pipe.close_reporting_batch(
                    batch_id="B", idempotency_key="close", expected_epoch=0
                )
            finally:
                pipe.close()

            self.assertTrue(closed["accepted"])
            self.assertEqual(
                closed["folded_yield"]["total_weighted_yield_str"],
                full["folded_yield"]["total_weighted_yield_str"],
            )
            self.assertEqual(
                closed["folded_yield"]["total_feedstock_weight_str"],
                full["folded_yield"]["total_feedstock_weight_str"],
            )
            self.assertEqual(
                closed["folded_yield"]["state_digest"],
                full["folded_yield"]["state_digest"],
            )
            self.assertEqual(
                closed["gradient_step"]["updated_weights"],
                full["gradient_step"]["updated_weights"],
            )
            self.assertEqual(closed["gradient_step"]["step_index"], 1)

    def test_arbitrary_many_pieces_single_gradient_step(self) -> None:
        pipe = ExtractionAlignmentPipeline(db_path=":memory:")
        try:
            for idx, reading in enumerate(self.readings):
                out = pipe.submit_vessel_batch(
                    readings=[reading], window_cutoff_ms=self.cutoff,
                    idempotency_key=f"p-{idx}", expected_epoch=0, batch_id="B",
                )
                self.assertTrue(out["staged"])
            closed = pipe.close_reporting_batch(
                batch_id="B", idempotency_key="close", expected_epoch=0
            )
            self.assertEqual(closed["gradient_step"]["step_index"], 1)
            self.assertEqual(pipe.ckpt_log.current_head().epoch_id, 1)
        finally:
            pipe.close()

    def test_duplicate_sample_inside_batch_keeps_highest_revision_once(self) -> None:
        pipe = ExtractionAlignmentPipeline(db_path=":memory:")
        try:
            r0 = self.readings[0]
            revised = VesselReading(
                sample_id=r0.sample_id, vessel_id=r0.vessel_id, sample_ts_ms=r0.sample_ts_ms,
                co2_density_kg_m3=r0.co2_density_kg_m3, pressure_mpa=r0.pressure_mpa,
                separator_temp_k=r0.separator_temp_k, flow_kg_min=r0.flow_kg_min,
                oil_yield_pct=r0.oil_yield_pct + 0.5, feedstock_kg=r0.feedstock_kg,
                revision=r0.revision + 1,
            )
            pipe.submit_vessel_batch(
                readings=[r0], window_cutoff_ms=self.cutoff,
                idempotency_key="p1", expected_epoch=0, batch_id="B",
            )
            pipe.submit_vessel_batch(
                readings=[revised, *self.readings[1:]], window_cutoff_ms=self.cutoff,
                idempotency_key="p2", expected_epoch=0, batch_id="B",
            )
            closed = pipe.close_reporting_batch(
                batch_id="B", idempotency_key="close", expected_epoch=0
            )
            full_readings = [revised, *self.readings[1:]]
            ref = ExtractionAlignmentPipeline(db_path=":memory:")
            ref_res = ref.submit_vessel_batch(
                readings=full_readings, window_cutoff_ms=self.cutoff,
                idempotency_key="ref", expected_epoch=0,
            )
            self.assertEqual(
                closed["folded_yield"]["state_digest"],
                ref_res["folded_yield"]["state_digest"],
            )
            ref.close()
        finally:
            pipe.close()


class TestIdempotentExactlyOnce(unittest.TestCase):
    def setUp(self) -> None:
        self.pipe = ExtractionAlignmentPipeline(db_path=":memory:")
        self.readings, self.cutoff = _load_sample(self.pipe)

    def tearDown(self) -> None:
        self.pipe.close()

    def test_retry_returns_original_receipt_without_second_weight_update(self) -> None:
        first = self.pipe.submit_vessel_batch(
            readings=self.readings, window_cutoff_ms=self.cutoff,
            idempotency_key="idem-1", expected_epoch=0,
        )
        weights_after_first = list(self.pipe.accumulator.weights)
        step_after_first = self.pipe.accumulator.step_index

        retry = self.pipe.submit_vessel_batch(
            readings=self.readings, window_cutoff_ms=self.cutoff,
            idempotency_key="idem-1", expected_epoch=0,
        )
        self.assertTrue(retry["idempotent_replay"])
        self.assertEqual(retry["commit_id"], first["commit_id"])
        self.assertEqual(self.pipe.accumulator.weights, tuple(weights_after_first))
        self.assertEqual(self.pipe.accumulator.step_index, step_after_first)
        self.assertEqual(self.pipe.ckpt_log.current_head().epoch_id, 1)
        self.assertEqual(len(self.pipe.ckpt_log.list_commits()), 1)

    def test_piece_and_close_retries_are_each_effective_once(self) -> None:
        p1 = self.pipe.submit_vessel_batch(
            readings=self.readings[:2], window_cutoff_ms=self.cutoff,
            idempotency_key="piece", expected_epoch=0, batch_id="B",
        )
        p1_retry = self.pipe.submit_vessel_batch(
            readings=self.readings[:2], window_cutoff_ms=self.cutoff,
            idempotency_key="piece", expected_epoch=0, batch_id="B",
        )
        self.assertEqual(p1_retry["staged_sample_count"], p1["staged_sample_count"])
        self.assertTrue(p1_retry["idempotent_replay"])

        self.pipe.submit_vessel_batch(
            readings=self.readings[2:], window_cutoff_ms=self.cutoff,
            idempotency_key="piece-2", expected_epoch=0, batch_id="B",
        )
        c1 = self.pipe.close_reporting_batch("B", "close", expected_epoch=0)
        weights = list(self.pipe.accumulator.weights)
        c2 = self.pipe.close_reporting_batch("B", "close", expected_epoch=0)
        self.assertTrue(c2["idempotent_replay"])
        self.assertEqual(c2["commit_id"], c1["commit_id"])
        self.assertEqual(self.pipe.accumulator.weights, tuple(weights))

        # closing an already-closed batch with a new key is a conflict, also replayable
        c3 = self.pipe.close_reporting_batch("B", "close-2", expected_epoch=0)
        self.assertFalse(c3["accepted"])
        c3_replay = self.pipe.close_reporting_batch("B", "close-2", expected_epoch=0)
        self.assertEqual(c3_replay["conflict_reason"], c3["conflict_reason"])
        self.assertTrue(c3_replay["idempotent_replay"])


class TestOverlappingConcurrentBatches(unittest.TestCase):
    def test_booked_samples_are_excluded_from_later_batches(self) -> None:
        pipe = ExtractionAlignmentPipeline(db_path=":memory:")
        try:
            readings, cutoff = _load_sample(pipe)
            first = pipe.submit_vessel_batch(
                readings=readings[:4], window_cutoff_ms=cutoff,
                idempotency_key="a", expected_epoch=0,
            )
            second = pipe.submit_vessel_batch(
                readings=readings[2:], window_cutoff_ms=cutoff,
                idempotency_key="b", expected_epoch=1,
            )
            overlap = {r.sample_id for r in readings[2:4]}
            self.assertEqual(set(second["already_booked_sample_ids"]), overlap)
            ref = pipe.submit_vessel_batch
            ref_pipe = ExtractionAlignmentPipeline(db_path=":memory:")
            ref_res = ref_pipe.submit_vessel_batch(
                readings=readings, window_cutoff_ms=cutoff,
                idempotency_key="ref", expected_epoch=0,
            )
            head = pipe.ckpt_log.current_head()
            self.assertEqual(
                head.active_yield_sum_str,
                ref_res["folded_yield"]["total_weighted_yield_str"],
            )
            self.assertEqual(
                head.active_weight_sum_str,
                ref_res["folded_yield"]["total_feedstock_weight_str"],
            )
            self.assertEqual(
                head.active_sample_count,
                ref_res["folded_yield"]["total_sample_count"],
            )
            ref_pipe.close()
        finally:
            pipe.close()

    def test_concurrent_submissions_are_serialized_without_double_booking(self) -> None:
        pipe = ExtractionAlignmentPipeline(db_path=":memory:")
        try:
            readings, cutoff = _load_sample(pipe)
            errors: list[Exception] = []
            results: list[dict] = []
            result_lock = threading.Lock()

            def worker(idx: int) -> None:
                try:
                    res = pipe.submit_vessel_batch(
                        readings=[readings[idx % len(readings)]],
                        window_cutoff_ms=cutoff,
                        idempotency_key=f"c-{idx}",
                        expected_epoch=None,
                    )
                    with result_lock:
                        results.append(res)
                except Exception as exc:  # pragma: no cover - surfaced via assertion
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])
            unique = {r.sample_id for r in readings if r.active and not r.is_purge and not r.is_padding}
            # Every unique sample is booked exactly once; rejected requests booked nothing.
            self.assertEqual(
                pipe.ckpt_log.current_head().active_sample_count,
                len(unique),
            )
            self.assertTrue(all(r["receipt_status_code"] in (200, 409) for r in results))

            # Replaying every request under concurrency never changes the ledger again.
            head_before = pipe.ckpt_log.current_head().to_dict()
            replay_threads = [
                threading.Thread(
                    target=pipe.submit_vessel_batch,
                    kwargs={
                        "readings": [readings[i % len(readings)]],
                        "window_cutoff_ms": cutoff,
                        "idempotency_key": f"c-{i}",
                        "expected_epoch": None,
                    },
                )
                for i in range(12)
            ]
            for t in replay_threads:
                t.start()
            for t in replay_threads:
                t.join()
            self.assertEqual(pipe.ckpt_log.current_head().to_dict(), head_before)
        finally:
            pipe.close()


class TestRestartReplay(unittest.TestCase):
    def test_retry_after_restart_replays_original_receipt_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = str(Path(tmp) / "restart.sqlite3")
            pipe = ExtractionAlignmentPipeline(db_path=db_file)
            readings, cutoff = _load_sample(pipe)
            first = pipe.submit_vessel_batch(
                readings=readings, window_cutoff_ms=cutoff,
                idempotency_key="durable", expected_epoch=0,
            )
            pipe.close()

            restarted = ExtractionAlignmentPipeline(db_path=db_file)
            try:
                self.assertEqual(
                    restarted.accumulator.weights,
                    tuple(first["gradient_step"]["updated_weights"]),
                )
                replay = restarted.submit_vessel_batch(
                    readings=readings, window_cutoff_ms=cutoff,
                    idempotency_key="durable", expected_epoch=0,
                )
                self.assertTrue(replay["idempotent_replay"])
                self.assertEqual(replay["commit_id"], first["commit_id"])
                self.assertEqual(restarted.ckpt_log.current_head().epoch_id, 1)
                self.assertEqual(
                    restarted.accumulator.weights,
                    tuple(first["gradient_step"]["updated_weights"]),
                )
            finally:
                restarted.close()

    def test_staged_batch_survives_restart_and_closes_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = str(Path(tmp) / "staging.sqlite3")
            pipe = ExtractionAlignmentPipeline(db_path=db_file)
            readings, cutoff = _load_sample(pipe)
            fresh = pipe.reconciler.synthesize_readings(4)
            fresh_cutoff = fresh[-1].sample_ts_ms + 1000
            pipe.submit_vessel_batch(
                readings=readings, window_cutoff_ms=cutoff,
                idempotency_key="seed", expected_epoch=0,
            )
            head_epoch = pipe.ckpt_log.current_head().epoch_id
            pipe.submit_vessel_batch(
                readings=fresh[:2], window_cutoff_ms=fresh_cutoff,
                idempotency_key="p1", expected_epoch=head_epoch, batch_id="B",
            )
            pipe.close()

            restarted = ExtractionAlignmentPipeline(db_path=db_file)
            try:
                staged = restarted.ckpt_log.get_staged_batch("B")
                self.assertIsNotNone(staged)
                self.assertEqual(staged.staged_count, 2)
                restarted.submit_vessel_batch(
                    readings=fresh[2:], window_cutoff_ms=fresh_cutoff,
                    idempotency_key="p2", expected_epoch=head_epoch, batch_id="B",
                )
                c1 = restarted.close_reporting_batch("B", "close", expected_epoch=head_epoch)
                self.assertTrue(c1["accepted"])
                self.assertEqual(c1["folded_yield"]["total_sample_count"], 4)
                c2 = restarted.close_reporting_batch("B", "close", expected_epoch=head_epoch)
                self.assertTrue(c2["idempotent_replay"])
                self.assertEqual(c2["commit_id"], c1["commit_id"])
            finally:
                restarted.close()


class TestRouterBatchEndpoints(unittest.TestCase):
    def test_close_route_registered(self) -> None:
        paths = {r["path"] for r in ROUTES_SPEC}
        self.assertIn("/api/v1/extractors/batches/close", paths)

    def test_router_staged_then_close_flow(self) -> None:
        pipe = ExtractionAlignmentPipeline(db_path=":memory:")
        router = ExtractionAPIRouter(pipe)
        try:
            readings, cutoff = _load_sample(pipe)
            body = {
                "idempotency_key": "r-piece",
                "batch_id": "RB",
                "expected_epoch": 0,
                "window_cutoff_ms": cutoff,
                "readings": [r.to_dict() for r in readings[:2]],
            }
            code, res = router.dispatch(
                "POST", "/api/v1/extractors/commit",
                json.dumps(body).encode("utf-8"),
            )
            self.assertEqual(code, 200)
            self.assertTrue(res["staged"])

            close_body = {
                "idempotency_key": "r-close",
                "batch_id": "RB",
                "expected_epoch": None,
                "window_cutoff_ms": cutoff,
            }
            code, res = router.dispatch(
                "POST", "/api/v1/extractors/batches/close",
                json.dumps(close_body).encode("utf-8"),
            )
            self.assertEqual(code, 200)
            self.assertTrue(res["accepted"])

            code, replay = router.dispatch(
                "POST", "/api/v1/extractors/batches/close",
                json.dumps(close_body).encode("utf-8"),
            )
            self.assertEqual(code, 200)
            self.assertTrue(replay["idempotent_replay"])
            self.assertEqual(replay["commit_id"], res["commit_id"])
        finally:
            pipe.close()

    def test_router_commit_supports_finalize_flag(self) -> None:
        pipe = ExtractionAlignmentPipeline(db_path=":memory:")
        router = ExtractionAPIRouter(pipe)
        try:
            readings, cutoff = _load_sample(pipe)
            body = {
                "idempotency_key": "r-final",
                "batch_id": "RF",
                "finalize": True,
                "expected_epoch": 0,
                "window_cutoff_ms": cutoff,
                "readings": [r.to_dict() for r in readings],
            }
            code, res = router.dispatch(
                "POST", "/api/v1/extractors/commit",
                json.dumps(body).encode("utf-8"),
            )
            self.assertEqual(code, 200)
            self.assertTrue(res["accepted"])
            self.assertEqual(res["batch_id"], "RF")
        finally:
            pipe.close()


if __name__ == "__main__":
    unittest.main()
