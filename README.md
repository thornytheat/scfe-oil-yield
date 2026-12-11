> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# scfe_oil_yield

Supercritical CO2 essential oil extraction telemetry alignment, exact multi-kettle shard reduction, micro-slice terpene gradient accumulation, and transactional SQLite WAL epoch checkpointing written strictly in Python 3.11 standard library.

## Quickstart

Run the full unit test suite and CLI probes directly with Python 3.11 (zero third-party dependencies):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
pytest -q
```

Run the built-in diagnostic, benchmark, and fault-replay CLI subcommands:

```bash
PYTHONPATH=src python3 -m scfe_oil_yield.cli demo
PYTHONPATH=src python3 -m scfe_oil_yield.cli bench --items 500 --batches 10
PYTHONPATH=src python3 -m scfe_oil_yield.cli fault-replay
```

Start the local HTTP API service on port 8080:

```bash
PYTHONPATH=src python3 -m scfe_oil_yield.cli serve --host 127.0.0.1 --port 8080
```

## Architecture & Modules

The codebase organizes supercritical CO2 extraction alignment into seven physically isolated subpackages arranged as a strict directed acyclic graph under `src/scfe_oil_yield/`:

- `vessel_batch_feed`: causal extraction-cycle cutoff enforcement, CO2 purge/padding slot masking, revision deduplication, canonical ordering, and deterministic micro slicing.
- `solubility_align`: anchor-shifted centered moments for CO2 density, vessel pressure, separator temperature, and flow rate; zero-variance and empty-kettle protection; log-domain shifted confidence weighting.
- `kettle_shard_fold`: 34-digit fixed-precision `Decimal` canonical per-kettle bucket folding and balanced binary pairwise tree reduction with associative merge and exact signed late-vessel retraction.
- `pressure_anomaly`: robust median-deviation separator surge detection, outlier-vessel attenuation/quarantine gating, bounded extreme-score normalization, and generation/revision fencing.
- `terpene_accum`: canonical micro-slice yield-model gradient accumulation, global L2 norm clipping, cycle learning-rate decay, and calibration-epoch/generation fencing.
- `extract_ckpt_log`: SQLite WAL checkpoint ledger (`extract_epochs`, `vessel_commits`, `retraction_audit`) with `BEGIN IMMEDIATE` optimistic epoch locking, idempotent commit keys, late-vessel retraction, and epoch rollback.
- `yield_reconciler`: six-topology parity verifier (`full`, `single`, `micro`, `shuffled`, `multi_kettle`, `padded`), fault-replay runner, and `tracemalloc` linear-memory probe.

### HTTP API Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/healthz` | Liveness status, active epoch, and current generation fence |
| `GET` | `/routes` | JSON descriptor of all supported endpoints |
| `POST` | `/api/v1/extractors/commit` | Single-shot commit, or stage a piece (`batch_id`) / one-shot finalize (`batch_id` + `"finalize": true`) of a multi-shard batch |
| `POST` | `/api/v1/extractors/batches/close` | Finalize a staged batch exactly once; retries replay the original receipt |
| `GET` | `/api/v1/extractors/epochs` | Inspect committed epochs, vessel commits, staged batches, and retraction audits |
| `POST` | `/api/v1/extractors/retract` | Retract a late vessel commit and advance downstream generation fences |
| `POST` | `/api/v1/extractors/rollback` | Roll back committed epochs and isolate stale downstream accumulators |

### Exactly-once reporting guarantees

- Pieces of the same `batch_id` are staged durably and finalized as one canonical batch, so arbitrary sharding produces Decimal-identical confidence-weighted yields, digest, and model weights to the full batch (one gradient step total).
- A global booked-sample registry ensures overlapping concurrent batches accept new readings before close while an already-booked reading never affects the ledger or weights again; overlaps are reported in `already_booked_sample_ids`.
- Every terminal response is persisted as a receipt keyed by `idempotency_key`. Timeout retries and post-restart retries return the original receipt (including original `409` conflicts) and are effective exactly once; model weights and step index are reconstructed from SQLite.

## Roadmap & Phase 2 Extensions

1. **Multi-botanical calibration profiles**: extend `terpene_accum` and `solubility_align` to maintain isolated regression weight vectors and thermodynamic scaling baselines per botanical feedstock species.
2. **Adaptive separator surge hysteresis**: add multi-cycle cooldown windows in `pressure_anomaly` so transiently quarantined vessels re-enter full weighting gradually after sustained operating stability.
3. **Incremental snapshot compaction**: introduce periodic checkpoint compaction in `extract_ckpt_log` to archive old rolled-back epoch rows while preserving immutable retraction audit trails.

## Optional Docker Deployment

To run the HTTP API inside a container image mapped to host port `18425`:

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18425/healthz
docker compose down
```
