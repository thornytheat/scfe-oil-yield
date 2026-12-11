# Technical Specification: scfe_oil_yield

## 1. Data Contracts

### 1.1 VesselReading

| Field | Type | Description |
| --- | --- | --- |
| `sample_id` | `str` | Unique telemetry sample identifier |
| `vessel_id` | `str` | Extractor kettle identifier (e.g. `kettle-01`) |
| `sample_ts_ms` | `int` | Event timestamp in UTC epoch milliseconds |
| `co2_density_kg_m3` | `float` | Supercritical CO2 fluid density (kg/m^3) |
| `pressure_mpa` | `float` | Extractor vessel pressure (MPa) |
| `separator_temp_k` | `float` | Separator stage temperature (K) |
| `flow_kg_min` | `float` | CO2 mass flow rate (kg/min) |
| `oil_yield_pct` | `float` | Measured essential oil yield percentage |
| `feedstock_kg` | `float` | Botanical charge mass (kg); must be `> 0` for active slots |
| `is_purge` | `bool` | True during depressurization/purge cycle (zero weight) |
| `is_padding` | `bool` | True for sentinel padding slots (zero weight) |
| `active` | `bool` | False for disabled extractor channels (zero weight) |
| `calibration_epoch` | `int` | Calibration epoch tag for fence validation |
| `revision` | `int` | Monotonic revision per vessel for deduplication |

### 1.2 SQLite WAL Tables (`extract_ckpt_log`)

- `extract_epochs`: stores `epoch_id`, `generation`, `status` (`active` or `rolled_back`), exact Decimal strings `active_yield_sum_str` and `active_weight_sum_str`, `active_sample_count`, `gradient_norm`, `state_digest`, and `created_at_ms`.
- `vessel_commits`: stores `commit_id`, unique `idempotency_key`, `epoch_id`, `generation`, `vessel_id`, `sample_count`, exact Decimal deltas `yield_delta_str` and `weight_delta_str`, `retracted`, and `created_at_ms`.
- `retraction_audit`: immutable audit trail for every late-vessel retraction and epoch rollback recording `previous_epoch`, `new_epoch`, `new_generation`, `reason`, and retracted Decimal sums.
- `staged_batches` / `staged_readings`: durable staging area for multi-shard batches. Pieces are upserted per `(batch_id, sample_id)` keeping the highest revision; the effective cutoff is the maximum piece cutoff. Rows are deleted atomically when the batch is finalized or closed as a no-op, surviving process restarts until then.
- `booked_samples`: global registry with primary key `sample_id` mapping each booked sample to its `batch_id` and `commit_id`. It guarantees each sample influences the ledger and model at most once even when concurrent batches overlap; rollback releases the rows belonging to invalidated commits.
- `request_receipts`: terminal response per unique `idempotency_key` (kind, batch, HTTP status, full JSON body). Retries and post-restart replays return this row verbatim instead of recomputing anything.
- `model_state`: singleton row persisting the terpene model generation fence, step index, and four Decimal-derived weights after every accepted commit, retraction, and rollback so model state is reconstructed after a restart.

All mutating ledger transactions execute inside explicit `BEGIN IMMEDIATE` blocks with `PRAGMA journal_mode=WAL` and `PRAGMA busy_timeout=5000`.

## 2. HTTP API Contract

- `GET /healthz`: returns `200 OK` with `{"status": "ok", "service": "scfe_oil_yield", "active_epoch": int, "generation_fence": int}`.
- `GET /routes`: returns `200 OK` with endpoint descriptors.
- `POST /api/v1/extractors/commit`: accepts `idempotency_key`, `window_cutoff_ms`, `readings`, optional `expected_epoch`, `micro_slice_size`, `submission_generation`. Without a `batch_id` the request is a backward-compatible single-shot commit. With `"batch_id": "<id>"` (and default `finalize=false`) readings are staged into a durable multi-shard batch and nothing is booked; `"finalize": true` stages the payload and closes that batch in one request. A terminal response (acceptance, conflict, or no-op) is persisted as a receipt keyed by `idempotency_key`: retries after a timeout or a process restart replay the original receipt verbatim and never move the ledger or model weights a second time.
- `POST /api/v1/extractors/batches/close`: accepts `batch_id`, `idempotency_key`, and optional `expected_epoch`, `micro_slice_size`, `submission_generation`. Alignment, intrinsic arbitration, confidence weighting, folding, and exactly one gradient step run over the whole canonical batch, so any arbitrary sharding of the same batch yields identical Decimal ledger totals, state digest, and model weights. Returns `409 Conflict` on epoch mismatch, stale generation, or an unknown/already-closed batch.
- `GET /api/v1/extractors/epochs?limit=20`: returns active head, generation fence, model weights, open staged batches, epochs, commits, and retraction audits.
- `POST /api/v1/extractors/retract`: accepts `commit_id` and `reason`. Retracts the commit, subtracts exact Decimal deltas, and advances downstream generation fences.
- `POST /api/v1/extractors/rollback`: accepts `target_epoch` and `reason`. Rolls back epochs `> target_epoch`, releases the affected rows from the booked-sample registry (their receipts remain replayable), and resets downstream accumulators to a higher generation fence.

### 2.1 Exactly-once and overlap rules

- A global `booked_samples` registry (SQLite, primary key `sample_id`) records every sample that has entered a committed epoch. Before any moment, arbitration, fold, or gradient math, already-booked readings are removed from a request, so concurrent partially overlapping batches can keep accepting new readings before close while an already-booked reading can never influence the ledger totals or model weights again. Their ids are returned in `already_booked_sample_ids`.
- All mutating requests pass through one process-local serialization gate and every ledger mutation runs inside `BEGIN IMMEDIATE`; the system (not the client) decides which request wins an epoch race, and losers receive a replayable `409` receipt.
- A request whose unbooked readings are all masked, stale, or previously booked returns `200` with `"noop": true` and does not advance the epoch, generation, or gradient step.
- Staged batches, receipts, booked samples, and model weights/step index are persisted to SQLite, so a restart reconstructs fences and weights, replays the original receipt for any retried idempotency key, and allows an open batch to be closed exactly once.

## 3. CLI Specification

- `python3 -m scfe_oil_yield.cli demo [--sample PATH]`: runs end-to-end sample ingestion and 6-topology parity check, emitting structured JSON.
- `python3 -m scfe_oil_yield.cli bench [--items N] [--batches B]`: runs `tracemalloc` bounded-memory and latency benchmark, outputting `throughput_items_per_sec`, `p95_ms`, and `peak_memory_kb`.
- `python3 -m scfe_oil_yield.cli fault-replay [--sample PATH]`: verifies topology parity, idempotent replay, late-vessel retraction exactness, stale-generation rejection, and rollback accumulator isolation.
- `python3 -m scfe_oil_yield.cli serve [--host HOST] [--port PORT] [--db-path PATH]`: runs the `ThreadingHTTPServer` REST API.

## 4. Planned Phase 2 Contract Additions

- Batch pagination cursors on `GET /api/v1/extractors/epochs` for multi-shift audit exports.
- Optional HMAC signature verification header for remote extractor edge gateways.
