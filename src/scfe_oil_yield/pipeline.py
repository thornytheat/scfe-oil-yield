"""End-to-end supercritical CO2 extraction alignment and checkpoint orchestration."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Any, Sequence

from scfe_oil_yield.extract_ckpt_log import ExtractCheckpointLog
from scfe_oil_yield.kettle_shard_fold import KettleShardFoldService
from scfe_oil_yield.pressure_anomaly import AnomalyPolicy, PressureAnomalyArbiter
from scfe_oil_yield.solubility_align import SolubilityAlignmentService
from scfe_oil_yield.terpene_accum import TerpeneGradientAccumulator, TerpeneModelConfig
from scfe_oil_yield.vessel_batch_feed import (
    ExtractionSliceConfig,
    VesselBatchFeedService,
    VesselReading,
)
from scfe_oil_yield.yield_reconciler import YieldReconcilerService


class ExtractionAlignmentPipeline:
    """Coordinates feed slicing, alignment, anomaly gating, folding, gradients, and WAL ledger.

    Concurrency model: every mutating request passes through a single process-local gate so
    that concurrent (partially overlapping) batches are serialized deterministically. All
    terminal responses are persisted as idempotent receipts in SQLite, which makes retries
    after a timeout or a process restart replay the original receipt verbatim without ever
    touching the ledger totals or the terpene model weights a second time.
    """

    def __init__(
        self,
        db_path: str = ":memory:",
        anomaly_policy: AnomalyPolicy | None = None,
        model_config: TerpeneModelConfig | None = None,
    ) -> None:
        self.feed = VesselBatchFeedService()
        self.align = SolubilityAlignmentService()
        self.fold = KettleShardFoldService()
        self.ckpt_log = ExtractCheckpointLog(db_path=db_path)
        gen = self.ckpt_log.current_generation()
        self.arbiter = PressureAnomalyArbiter(
            policy=anomaly_policy,
            active_generation=gen,
        )
        self.accumulator = TerpeneGradientAccumulator(
            config=model_config,
            calibration_epoch=1,
            generation_fence=gen,
        )
        self.reconciler = YieldReconcilerService()
        self._gate = threading.RLock()
        self._restore_runtime_state()

    def close(self) -> None:
        self.ckpt_log.close()

    def _restore_runtime_state(self) -> None:
        """Rebuild model weights/step and downstream fences from durable checkpoint state."""
        gen = self.ckpt_log.current_generation()
        self.arbiter.reset_generation_fence(gen)
        saved = self.ckpt_log.load_model_state()
        if saved is None:
            self.accumulator.reset_on_fence_change(new_generation=gen)
            return
        weights = tuple(float(w) for w in json.loads(saved.weights_json))
        if saved.generation > gen:
            gen = saved.generation
        self.accumulator.restore_persisted_state(
            generation=gen,
            step_index=saved.step_index,
            weights=weights,
        )

    def load_sample_payload(self, path: str | Path) -> dict[str, Any]:
        with Path(path).open("r", encoding="utf-8") as fh:
            return json.load(fh)

    # ------------------------------------------------------------------
    # Receipt helpers
    # ------------------------------------------------------------------

    def _load_receipt(self, idempotency_key: str) -> dict[str, Any] | None:
        record = self.ckpt_log.get_receipt(idempotency_key)
        if record is None:
            return None
        body = json.loads(record.response_json)
        body["idempotent_replay"] = True
        body["receipt_status_code"] = record.status_code
        return body

    def _store_receipt(
        self,
        idempotency_key: str,
        kind: str,
        batch_id: str,
        result: dict[str, Any],
    ) -> dict[str, Any]:
        status_code = 200 if result.get("accepted") else 409
        self.ckpt_log.save_receipt(
            idempotency_key=idempotency_key,
            kind=kind,
            batch_id=batch_id,
            status_code=status_code,
            response=result,
        )
        result["receipt_status_code"] = status_code
        return result

    # ------------------------------------------------------------------
    # Multi-shard batch staging
    # ------------------------------------------------------------------

    def stage_batch_piece(
        self,
        readings: Sequence[VesselReading],
        window_cutoff_ms: int,
        idempotency_key: str,
        batch_id: str,
    ) -> dict[str, Any]:
        """Buffer one piece of a multi-shard reporting batch without booking anything."""
        with self._gate:
            replay = self._load_receipt(idempotency_key)
            if replay is not None:
                return replay

            head = self.ckpt_log.current_head()
            existing = self.ckpt_log.get_staged_batch(batch_id)
            if existing is None and self._batch_was_finalized(batch_id):
                result = {
                    "accepted": False,
                    "conflict_reason": "batch_already_closed",
                    "batch_id": batch_id,
                    "active_epoch": head.epoch_id,
                    "active_generation": self.ckpt_log.current_generation(),
                }
                return self._store_receipt(idempotency_key, "piece_rejected", batch_id, result)

            effective_cutoff = int(window_cutoff_ms)
            if existing is not None:
                effective_cutoff = max(effective_cutoff, existing.window_cutoff_ms)

            payloads = [reading.to_dict() for reading in readings]
            staged = self.ckpt_log.stage_readings(
                batch_id=batch_id,
                window_cutoff_ms=effective_cutoff,
                readings=payloads,
            )
            result = {
                "accepted": True,
                "idempotent_replay": False,
                "staged": True,
                "batch_id": batch_id,
                "window_cutoff_ms": effective_cutoff,
                "staged_sample_count": staged.staged_count,
                "piece_sample_count": len(payloads),
                "active_epoch": head.epoch_id,
                "active_generation": self.ckpt_log.current_generation(),
            }
            return self._store_receipt(idempotency_key, "piece", batch_id, result)

    def _batch_was_finalized(self, batch_id: str) -> bool:
        return self.ckpt_log.commit_exists(f"batch-close:{batch_id}")

    def close_reporting_batch(
        self,
        batch_id: str,
        idempotency_key: str,
        expected_epoch: int | None = None,
        micro_slice_size: int = 2,
        submission_generation: int | None = None,
    ) -> dict[str, Any]:
        """Finalize a staged batch: align/fold/update once over the entire canonical batch."""
        with self._gate:
            replay = self._load_receipt(idempotency_key)
            if replay is not None:
                return replay

            staged = self.ckpt_log.get_staged_batch(batch_id)
            if staged is None:
                head = self.ckpt_log.current_head()
                result = {
                    "accepted": False,
                    "conflict_reason": "unknown_or_closed_batch",
                    "batch_id": batch_id,
                    "active_epoch": head.epoch_id,
                    "active_generation": self.ckpt_log.current_generation(),
                }
                return self._store_receipt(idempotency_key, "close_rejected", batch_id, result)

            staged_rows = self.ckpt_log.get_staged_readings(batch_id)
            readings = [
                VesselReading.from_dict(json.loads(row.payload_json)) for row in staged_rows
            ]
            result = self._finalize(
                readings=readings,
                window_cutoff_ms=staged.window_cutoff_ms,
                ledger_idempotency_key=f"batch-close:{batch_id}",
                receipt_idempotency_key=idempotency_key,
                expected_epoch=expected_epoch,
                micro_slice_size=micro_slice_size,
                submission_generation=submission_generation,
                batch_id=batch_id,
                kind="close",
            )
            return result

    # ------------------------------------------------------------------
    # Single-shot submission (backward compatible) and shared finalize path
    # ------------------------------------------------------------------

    def submit_vessel_batch(
        self,
        readings: Sequence[VesselReading],
        window_cutoff_ms: int,
        idempotency_key: str,
        expected_epoch: int | None = None,
        micro_slice_size: int = 2,
        submission_generation: int | None = None,
        batch_id: str | None = None,
        finalize: bool = False,
    ) -> dict[str, Any]:
        """Execute full numerical pipeline and commit shard totals to SQLite WAL ledger."""
        with self._gate:
            replay = self._load_receipt(idempotency_key)
            if replay is not None:
                return replay

            if batch_id is not None and not finalize:
                return self.stage_batch_piece(
                    readings=readings,
                    window_cutoff_ms=window_cutoff_ms,
                    idempotency_key=idempotency_key,
                    batch_id=batch_id,
                )
            if batch_id is not None and finalize:
                # One-shot finalize: stage the supplied readings alongside any earlier
                # pieces of this batch, then close the whole canonical batch exactly once.
                staged = self.ckpt_log.get_staged_batch(batch_id)
                if staged is None and self._batch_was_finalized(batch_id):
                    head = self.ckpt_log.current_head()
                    result = {
                        "accepted": False,
                        "conflict_reason": "batch_already_closed",
                        "batch_id": batch_id,
                        "active_epoch": head.epoch_id,
                        "active_generation": self.ckpt_log.current_generation(),
                    }
                    return self._store_receipt(
                        idempotency_key, "close_rejected", batch_id, result
                    )
                effective_cutoff = int(window_cutoff_ms)
                if staged is not None:
                    effective_cutoff = max(effective_cutoff, staged.window_cutoff_ms)
                self.ckpt_log.stage_readings(
                    batch_id=batch_id,
                    window_cutoff_ms=effective_cutoff,
                    readings=[reading.to_dict() for reading in readings],
                )
                return self.close_reporting_batch(
                    batch_id=batch_id,
                    idempotency_key=idempotency_key,
                    expected_epoch=expected_epoch,
                    micro_slice_size=micro_slice_size,
                    submission_generation=submission_generation,
                )

            effective_batch_id = f"single:{idempotency_key}"
            return self._finalize(
                readings=readings,
                window_cutoff_ms=window_cutoff_ms,
                ledger_idempotency_key=idempotency_key,
                receipt_idempotency_key=idempotency_key,
                expected_epoch=expected_epoch,
                micro_slice_size=micro_slice_size,
                submission_generation=submission_generation,
                batch_id=effective_batch_id,
                kind="single",
            )

    def _finalize(
        self,
        readings: Sequence[VesselReading],
        window_cutoff_ms: int,
        ledger_idempotency_key: str,
        receipt_idempotency_key: str,
        expected_epoch: int | None,
        micro_slice_size: int,
        submission_generation: int | None,
        batch_id: str,
        kind: str,
    ) -> dict[str, Any]:
        """Shared, exactly-once finalization used by single-shot commits and batch closes."""
        head = self.ckpt_log.current_head()
        active_gen = self.ckpt_log.current_generation()
        target_epoch = head.epoch_id if expected_epoch is None else int(expected_epoch)
        eff_gen = active_gen if submission_generation is None else int(submission_generation)

        cfg = ExtractionSliceConfig(
            window_cutoff_ms=window_cutoff_ms,
            micro_slice_size=max(1, int(micro_slice_size)),
        )

        # Already-booked readings (from a concurrent overlapping batch) are removed before
        # any moment, arbitration, fold, or gradient math: they must never influence the
        # ledger or the model weights again.
        incoming_ids = [reading.sample_id for reading in readings]
        already_booked = self.ckpt_log.list_booked_sample_ids(incoming_ids)
        unbooked = [reading for reading in readings if reading.sample_id not in already_booked]

        active_readings, _, feed_summary = self.feed.filter_and_mask(unbooked, cfg)
        alignment = self.align.align_readings(active_readings)
        # Intrinsic (sample-deterministic) arbitration: per-vessel attenuation must not
        # depend on which other shards/vessels share the request, otherwise arbitrary
        # splitting of the same logical batch would change ledger totals and weights.
        arbitration = self.arbiter.evaluate_vessels_intrinsic(
            active_readings,
            submission_generation=eff_gen,
        )
        # Un-normalized per-sample confidence: identical for a sample whether it arrives
        # alone, in a micro slice, or inside the full batch close.
        confidence_by_sample = self.align.intrinsic_confidence_factors(active_readings)
        if arbitration.rejected_stale_vessels and not any(
            v > 0.0 for v in arbitration.attenuation_by_vessel.values()
        ):
            result = {
                "accepted": False,
                "reason": "stale_generation_or_revision",
                "batch_id": batch_id,
                "active_epoch": head.epoch_id,
                "active_generation": active_gen,
                "rejected_stale_vessels": list(arbitration.rejected_stale_vessels),
            }
            return self._store_receipt(receipt_idempotency_key, f"{kind}_rejected", batch_id, result)

        slices, _ = self.feed.slice_micro_batches(active_readings, cfg)
        partials = [
            self.fold.fold_readings(
                chunk,
                attenuation_by_vessel=arbitration.attenuation_by_vessel,
                confidence_by_sample=confidence_by_sample,
            )
            for chunk in slices
            if chunk
        ]
        folded = self.fold.merge_reports(partials)

        if eff_gen != self.accumulator.generation_fence:
            result = {
                "accepted": False,
                "reason": "stale_accumulator_generation",
                "batch_id": batch_id,
                "active_epoch": head.epoch_id,
                "active_generation": active_gen,
            }
            return self._store_receipt(receipt_idempotency_key, f"{kind}_rejected", batch_id, result)

        if folded.total_sample_count == 0:
            # No bookable active samples (all masked, stale, or already booked): report a
            # no-op receipt without advancing the gradient step, ledger epoch, or generation.
            self.ckpt_log.delete_staged_batch(batch_id)
            new_head = self.ckpt_log.current_head()
            result = {
                "accepted": True,
                "idempotent_replay": False,
                "noop": True,
                "reason": "no_new_bookable_samples",
                "batch_id": batch_id,
                "epoch_id": new_head.epoch_id,
                "generation": self.ckpt_log.current_generation(),
                "already_booked_sample_ids": sorted(already_booked),
                "feed_summary": {
                    "total_received": feed_summary.total_received,
                    "accepted_count": feed_summary.accepted_count,
                    "future_rejected_count": feed_summary.future_rejected_count,
                    "masked_count": feed_summary.masked_count,
                },
                "quarantined_vessels": list(arbitration.quarantined_vessels),
                "folded_yield": folded.to_dict(),
                "gradient_step": {
                    "step_index": self.accumulator.step_index,
                    "calibration_epoch": self.accumulator.calibration_epoch,
                    "generation": eff_gen,
                    "sample_count": 0,
                    "raw_grad_norm": 0.0,
                    "clipped_grad_norm": 0.0,
                    "was_clipped": False,
                    "effective_lr": 0.0,
                    "mean_gradient": (0.0, 0.0, 0.0, 0.0),
                    "updated_weights": list(self.accumulator.weights),
                    "rejected_stale_count": 0,
                },
                "ledger_head": new_head.to_dict(),
            }
            return self._store_receipt(receipt_idempotency_key, f"{kind}_noop", batch_id, result)

        for chunk in slices:
            self.accumulator.accumulate_micro_slice(
                chunk,
                generation=eff_gen,
                arbitration=arbitration,
                confidence_by_sample=confidence_by_sample,
            )
        step_res = self.accumulator.commit_step(generation=eff_gen, folded_report=folded)

        vessel_label = (
            ",".join(sorted({b.vessel_id for b in folded.per_kettle_buckets}))
            or "empty_kettle"
        )
        commit_res = self.ckpt_log.finalize_batch(
            batch_id=batch_id,
            vessel_id=vessel_label,
            sample_count=folded.total_sample_count,
            yield_delta_str=folded.total_weighted_yield_str,
            weight_delta_str=folded.total_feedstock_weight_str,
            gradient_norm=step_res.clipped_grad_norm,
            state_digest=folded.state_digest,
            booked_sample_ids=list(folded.active_sample_ids),
            idempotency_key=ledger_idempotency_key,
            expected_epoch=target_epoch,
        )
        if not commit_res.accepted:
            # Epoch mismatch: the model step must not count. Roll the accumulator back to the
            # last durable snapshot before reporting the conflict.
            self._restore_runtime_state()
            result = {
                "accepted": False,
                "idempotent_replay": False,
                "conflict_reason": commit_res.conflict_reason,
                "batch_id": batch_id,
                "active_epoch": self.ckpt_log.current_head().epoch_id,
                "active_generation": self.ckpt_log.current_generation(),
            }
            return self._store_receipt(receipt_idempotency_key, f"{kind}_conflict", batch_id, result)

        self.arbiter.reset_generation_fence(commit_res.generation)
        self.accumulator.reset_on_fence_change(
            new_generation=commit_res.generation,
            restore_step_index=step_res.step_index,
        )
        self.ckpt_log.save_model_state(
            generation=commit_res.generation,
            step_index=step_res.step_index,
            weights=step_res.updated_weights,
        )

        new_head = self.ckpt_log.current_head()
        result = {
            "accepted": True,
            "idempotent_replay": False,
            "batch_id": batch_id,
            "conflict_reason": commit_res.conflict_reason,
            "commit_id": commit_res.commit_id,
            "epoch_id": new_head.epoch_id,
            "generation": self.ckpt_log.current_generation(),
            "already_booked_sample_ids": sorted(already_booked),
            "feed_summary": {
                "total_received": feed_summary.total_received,
                "accepted_count": feed_summary.accepted_count,
                "future_rejected_count": feed_summary.future_rejected_count,
                "masked_count": feed_summary.masked_count,
            },
            "quarantined_vessels": list(arbitration.quarantined_vessels),
            "folded_yield": folded.to_dict(),
            "gradient_step": step_res.to_dict(),
            "ledger_head": new_head.to_dict(),
        }
        return self._store_receipt(receipt_idempotency_key, kind, batch_id, result)

    def retract_commit(self, commit_id: int, reason: str = "late_vessel_retraction") -> dict[str, Any]:
        """Retract a committed shard and fence downstream arbiter & gradient accumulator."""
        with self._gate:
            audit = self.ckpt_log.retract_vessel_commit(commit_id=commit_id, reason=reason)
            self.arbiter.reset_generation_fence(audit.new_generation)
            self.accumulator.reset_on_fence_change(new_generation=audit.new_generation)
            self.ckpt_log.save_model_state(
                generation=audit.new_generation,
                step_index=self.accumulator.step_index,
                weights=self.accumulator.weights,
            )
            return {
                "retracted": True,
                "audit": audit.to_dict(),
                "ledger_head": self.ckpt_log.current_head().to_dict(),
                "downstream_generation_fence": self.accumulator.generation_fence,
            }

    def rollback_epoch(self, target_epoch: int, reason: str = "epoch_rollback") -> dict[str, Any]:
        """Roll back ledger to target_epoch and isolate stale downstream accumulators."""
        with self._gate:
            rb = self.ckpt_log.rollback_to_epoch(target_epoch=target_epoch, reason=reason)
            self.arbiter.reset_generation_fence(rb.new_generation)
            self.accumulator.reset_on_fence_change(new_generation=rb.new_generation)
            self.ckpt_log.save_model_state(
                generation=rb.new_generation,
                step_index=self.accumulator.step_index,
                weights=self.accumulator.weights,
            )
            return {
                "rolled_back": True,
                "previous_epoch": rb.previous_epoch,
                "target_epoch": rb.target_epoch,
                "new_generation": rb.new_generation,
                "invalidated_commits": rb.invalidated_commits,
                "restored_yield_sum_str": rb.restored_yield_sum_str,
                "restored_weight_sum_str": rb.restored_weight_sum_str,
                "restored_sample_count": rb.restored_sample_count,
                "downstream_generation_fence": self.accumulator.generation_fence,
            }

    def get_epochs_snapshot(self, limit: int = 20) -> dict[str, Any]:
        """Return active head, generation fence, recent epochs, and commits."""
        with self._gate:
            return {
                "head": self.ckpt_log.current_head().to_dict(),
                "generation_fence": self.ckpt_log.current_generation(),
                "model_weights": list(self.accumulator.weights),
                "staged_batches": [b.__dict__ for b in self.ckpt_log.list_staged_batches()],
                "epochs": [e.to_dict() for e in self.ckpt_log.list_epochs(limit=limit)],
                "commits": [c.to_dict() for c in self.ckpt_log.list_commits()],
                "retractions": [r.to_dict() for r in self.ckpt_log.list_retractions(limit=limit)],
            }
