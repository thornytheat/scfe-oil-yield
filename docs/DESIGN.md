# Design Overview: scfe_oil_yield

## 1. Domain Problem

Supercritical CO2 essential oil extraction plants operate parallel high-pressure extractor kettles feeding staged separators. Telemetry packets arrive asynchronously from multiple kettles, interleaved with CO2 depressurization purge cycles, fixed-width padding slots, and occasional separator pressure surges. Naive floating-point aggregation produces divergent yield estimates and model weight updates whenever telemetry arrives in different chunk sizes, arrival orders, or kettle partitions.

`scfe_oil_yield` enforces exact numerical alignment across single-record, micro-slice, full-window, shuffled, multi-kettle, and padded execution topologies while maintaining a crash-safe SQLite WAL checkpoint ledger.

## 2. Module Dependency Graph (Strict DAG)

```text
vessel_batch_feed      extract_ckpt_log
   |        \                  |
   v         v                 |
solubility_align  kettle_shard_fold
   |                 |         |
   v                 |         |
pressure_anomaly     |         |
        \            |         |
         v           v         |
        terpene_accum          |
               \     |        /
                v    v       v
               yield_reconciler
                     |
                     v
                 pipeline -> http_api / cli
```

Cross-package imports only target public module facades (`__init__`, `contracts`, or `service`), keeping internal implementation helpers encapsulated within each subpackage.

## 3. Numerical Alignment Guarantees

- **Causal Window Isolation**: Every reading must satisfy `sample_ts_ms <= window_cutoff_ms` (and optional lower bound). Purge slots, padding sentinels, inactive vessels, non-positive feedstock weights, and non-finite readings are assigned zero contribution before any moment or gradient calculation.
- **Offset-Invariant Centered Moments**: Telemetry channels with large constant baselines are centered relative to a deterministic sorted anchor inside a 34-digit `Decimal` context before computing variance and standard deviation. Empty kettles and zero-variance channels return finite zero-standardized coordinates without division errors.
- **Topology-Invariant Folding**: Active kettle records are canonically ordered by `(vessel_id, sample_ts_ms, sample_id)`, folded per kettle via balanced binary pairwise tree reduction in 34-digit `Decimal` arithmetic, and associatively merged across shards. Late-vessel retraction performs exact signed subtraction in the same precision domain.
- **Overflow-Safe Surge Weighting**: Extreme separator surge scores are shifted by the maximum score in log domain with an exponential underflow floor (`-700.0`), guaranteeing finite normalized trust weights summing strictly to `1.0`.
- **Epoch & Generation Fencing**: Micro-slice gradients are buffered in canonical 34-digit `Decimal` form and folded prior to L2 norm clipping and learning-rate decay. Any SQLite WAL rollback or late-vessel retraction atomically increments the monotonic `generation` fence, clearing uncommitted buffers and blocking stale writers across `extract_ckpt_log`, `pressure_anomaly`, and `terpene_accum`.

## 3a. Exactly-once Multi-shard Reporting

- **Staged batches**: pieces carrying the same `batch_id` are staged in SQLite without touching the ledger. On close, the canonical whole batch (highest revision per `sample_id`, deterministic ordering, maximum piece cutoff) passes once through alignment, arbitration, folding, and a single gradient step. Consequently any arbitrary sharding of one logical batch reproduces the exact full-batch Decimal totals, digest, and model weights.
- **Sample-intrinsic arbitration and confidence**: fleet-relative median/MAD verdicts and softmax confidence weights are functions of the sibling set in a request, so they change when a batch is split. The commit pipeline instead uses `evaluate_vessels_intrinsic` (fixed physical pressure/temperature envelopes) and un-normalized `intrinsic_confidence_factor` values (`exp(-0.5 * deviation^2)` in 34-digit Decimal, quantized to 18 places). Both depend only on the reading itself, are invariant to shard topology and overlap, and keep pairwise tree sums exactly associative inside the 34-digit context. The fleet-relative methods remain available for diagnostics and the six-topology reconciler.
- **Global booked-sample registry**: a `sample_id` enters the ledger at most once. Already-booked readings are stripped before any numerical stage, so overlapping concurrent batches keep accepting unbooked readings before close while booked readings can never again change totals or weights; their ids are reported back for audit.
- **Serialization gate and durable receipts**: one process-local lock plus `BEGIN IMMEDIATE` serializes all writers; the system, not the client, picks the single winner of an epoch race. Every terminal response (including `409` conflicts and no-ops) is stored in `request_receipts` and replayed verbatim on retry. Model weights/step are persisted per generation, so a restart reconstructs fences and weights, retries the original batch once, and returns the original receipt.

## 4. Phase 2 Extension Opportunities

- **Cross-plant federated epoch reconciliation**: synchronize `KettleBucket` canonical digests across distributed extraction facilities before global yield model aggregation.
- **Streaming SSE telemetry endpoint**: expose real-time epoch transitions and quarantine events over server-sent events using the stdlib HTTP server.
- **Thermodynamic equation-of-state coupling**: augment raw CO2 density standardization with Peng-Robinson compressibility residuals for mixed cosolvent runs.
