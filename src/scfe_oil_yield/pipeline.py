"""End-to-end supercritical CO2 extraction alignment and checkpoint orchestration."""

from __future__ import annotations

import json
from pathlib import Path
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
    """Coordinates feed slicing, alignment, anomaly gating, folding, gradients, and WAL ledger."""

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
        head = self.ckpt_log.current_head()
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
        self._last_epoch = head.epoch_id

    def close(self) -> None:
        self.ckpt_log.close()

    def load_sample_payload(self, path: str | Path) -> dict[str, Any]:
        with Path(path).open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def submit_vessel_batch(
        self,
        readings: Sequence[VesselReading],
        window_cutoff_ms: int,
        idempotency_key: str,
        expected_epoch: int | None = None,
        micro_slice_size: int = 2,
        submission_generation: int | None = None,
    ) -> dict[str, Any]:
        """Execute full numerical pipeline and commit shard totals to SQLite WAL ledger."""
        head = self.ckpt_log.current_head()
        active_gen = self.ckpt_log.current_generation()
        target_epoch = head.epoch_id if expected_epoch is None else int(expected_epoch)
        eff_gen = active_gen if submission_generation is None else int(submission_generation)

        cfg = ExtractionSliceConfig(
            window_cutoff_ms=window_cutoff_ms,
            micro_slice_size=max(1, int(micro_slice_size)),
        )
        active_readings, _, feed_summary = self.feed.filter_and_mask(readings, cfg)
        alignment = self.align.align_readings(active_readings)
        arbitration = self.arbiter.evaluate_vessels(
            active_readings,
            alignment=alignment,
            submission_generation=eff_gen,
        )
        if arbitration.rejected_stale_vessels and not any(
            v > 0.0 for v in arbitration.attenuation_by_vessel.values()
        ):
            return {
                "accepted": False,
                "reason": "stale_generation_or_revision",
                "active_epoch": head.epoch_id,
                "active_generation": active_gen,
                "rejected_stale_vessels": list(arbitration.rejected_stale_vessels),
            }

        slices, _ = self.feed.slice_micro_batches(active_readings, cfg)
        partials = [
            self.fold.fold_readings(chunk, attenuation_by_vessel=arbitration.attenuation_by_vessel)
            for chunk in slices
            if chunk
        ]
        folded = self.fold.merge_reports(partials)

        if eff_gen != self.accumulator.generation_fence:
            return {
                "accepted": False,
                "reason": "stale_accumulator_generation",
                "active_epoch": head.epoch_id,
                "active_generation": active_gen,
            }

        for chunk in slices:
            self.accumulator.accumulate_micro_slice(
                chunk,
                generation=eff_gen,
                arbitration=arbitration,
            )
        step_res = self.accumulator.commit_step(generation=eff_gen, folded_report=folded)

        vessel_label = (
            ",".join(sorted({b.vessel_id for b in folded.per_kettle_buckets}))
            or "empty_kettle"
        )
        commit_res = self.ckpt_log.commit_vessel_batch(
            idempotency_key=idempotency_key,
            expected_epoch=target_epoch,
            vessel_id=vessel_label,
            sample_count=folded.total_sample_count,
            yield_delta_str=folded.total_weighted_yield_str,
            weight_delta_str=folded.total_feedstock_weight_str,
            gradient_norm=step_res.clipped_grad_norm,
            state_digest=folded.state_digest,
        )
        if commit_res.accepted and not commit_res.idempotent_replay:
            # Synchronize downstream generation fences to the committed generation
            self.arbiter.reset_generation_fence(commit_res.generation)
            self.accumulator.reset_on_fence_change(
                new_generation=commit_res.generation,
                restore_step_index=step_res.step_index,
            )

        new_head = self.ckpt_log.current_head()
        return {
            "accepted": commit_res.accepted,
            "idempotent_replay": commit_res.idempotent_replay,
            "conflict_reason": commit_res.conflict_reason,
            "commit_id": commit_res.commit_id,
            "epoch_id": new_head.epoch_id,
            "generation": self.ckpt_log.current_generation(),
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

    def retract_commit(self, commit_id: int, reason: str = "late_vessel_retraction") -> dict[str, Any]:
        """Retract a committed shard and fence downstream arbiter & gradient accumulator."""
        audit = self.ckpt_log.retract_vessel_commit(commit_id=commit_id, reason=reason)
        self.arbiter.reset_generation_fence(audit.new_generation)
        self.accumulator.reset_on_fence_change(new_generation=audit.new_generation)
        return {
            "retracted": True,
            "audit": audit.to_dict(),
            "ledger_head": self.ckpt_log.current_head().to_dict(),
            "downstream_generation_fence": self.accumulator.generation_fence,
        }

    def rollback_epoch(self, target_epoch: int, reason: str = "epoch_rollback") -> dict[str, Any]:
        """Roll back ledger to target_epoch and isolate stale downstream accumulators."""
        rb = self.ckpt_log.rollback_to_epoch(target_epoch=target_epoch, reason=reason)
        self.arbiter.reset_generation_fence(rb.new_generation)
        self.accumulator.reset_on_fence_change(new_generation=rb.new_generation)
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
        return {
            "head": self.ckpt_log.current_head().to_dict(),
            "generation_fence": self.ckpt_log.current_generation(),
            "model_weights": list(self.accumulator.weights),
            "epochs": [e.to_dict() for e in self.ckpt_log.list_epochs(limit=limit)],
            "commits": [c.to_dict() for c in self.ckpt_log.list_commits()],
            "retractions": [r.to_dict() for r in self.ckpt_log.list_retractions(limit=limit)],
        }
