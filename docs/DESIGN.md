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

## 4. Phase 2 Extension Opportunities

- **Cross-plant federated epoch reconciliation**: synchronize `KettleBucket` canonical digests across distributed extraction facilities before global yield model aggregation.
- **Streaming SSE telemetry endpoint**: expose real-time epoch transitions and quarantine events over server-sent events using the stdlib HTTP server.
- **Thermodynamic equation-of-state coupling**: augment raw CO2 density standardization with Peng-Robinson compressibility residuals for mixed cosolvent runs.
