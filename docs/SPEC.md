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

All mutating ledger transactions execute inside explicit `BEGIN IMMEDIATE` blocks with `PRAGMA journal_mode=WAL` and `PRAGMA busy_timeout=5000`.

## 2. HTTP API Contract

- `GET /healthz`: returns `200 OK` with `{"status": "ok", "service": "scfe_oil_yield", "active_epoch": int, "generation_fence": int}`.
- `GET /routes`: returns `200 OK` with endpoint descriptors.
- `POST /api/v1/extractors/commit`: accepts `idempotency_key`, `window_cutoff_ms`, `readings`, optional `expected_epoch`, `micro_slice_size`, `submission_generation`. Returns `200 OK` on accepted/idempotent commit, `409 Conflict` on epoch mismatch or stale generation, `400 Bad Request` on malformed input.
- `GET /api/v1/extractors/epochs?limit=20`: returns active head, generation fence, model weights, epochs, commits, and retraction audits.
- `POST /api/v1/extractors/retract`: accepts `commit_id` and `reason`. Retracts the commit, subtracts exact Decimal deltas, and advances downstream generation fences.
- `POST /api/v1/extractors/rollback`: accepts `target_epoch` and `reason`. Rolls back epochs `> target_epoch` and resets downstream accumulators to a higher generation fence.

## 3. CLI Specification

- `python3 -m scfe_oil_yield.cli demo [--sample PATH]`: runs end-to-end sample ingestion and 6-topology parity check, emitting structured JSON.
- `python3 -m scfe_oil_yield.cli bench [--items N] [--batches B]`: runs `tracemalloc` bounded-memory and latency benchmark, outputting `throughput_items_per_sec`, `p95_ms`, and `peak_memory_kb`.
- `python3 -m scfe_oil_yield.cli fault-replay [--sample PATH]`: verifies topology parity, idempotent replay, late-vessel retraction exactness, stale-generation rejection, and rollback accumulator isolation.
- `python3 -m scfe_oil_yield.cli serve [--host HOST] [--port PORT] [--db-path PATH]`: runs the `ThreadingHTTPServer` REST API.

## 4. Planned Phase 2 Contract Additions

- Batch pagination cursors on `GET /api/v1/extractors/epochs` for multi-shift audit exports.
- Optional HMAC signature verification header for remote extractor edge gateways.
