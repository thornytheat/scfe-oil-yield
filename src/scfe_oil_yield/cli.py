"""Command-line entry point for demo, bench, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Sequence

from .http_api import create_http_server
from .pipeline import ExtractionAlignmentPipeline
from .yield_reconciler import YieldReconcilerService


def _default_sample_path() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    candidate = repo_root / "sample_data" / "lavender_vessel_01.json"
    if candidate.exists():
        return candidate
    return Path("sample_data") / "lavender_vessel_01.json"


def run_demo_command(sample_path: str | None = None) -> dict[str, object]:
    """Execute an end-to-end supercritical oil yield alignment demonstration."""
    pipeline = ExtractionAlignmentPipeline(db_path=":memory:")
    try:
        path = Path(sample_path) if sample_path else _default_sample_path()
        if path.exists():
            payload = pipeline.load_sample_payload(path)
            readings = pipeline.feed.parse_readings(payload)
            cutoff = int(payload["window_cutoff_ms"])
        else:
            readings = pipeline.reconciler.synthesize_readings(12)
            cutoff = readings[-1].sample_ts_ms + 1000

        commit_out = pipeline.submit_vessel_batch(
            readings=readings,
            window_cutoff_ms=cutoff,
            idempotency_key="demo-run-001",
            expected_epoch=0,
            micro_slice_size=2,
        )
        parity = pipeline.reconciler.verify_topology_parity(
            readings=readings,
            window_cutoff_ms=cutoff,
            micro_slice_size=2,
        )
        return {
            "command": "demo",
            "status": "ok",
            "sample_source": str(path),
            "commit_summary": commit_out,
            "parity_all_match": parity.all_match,
            "max_yield_abs_diff": parity.max_yield_abs_diff,
            "max_weight_abs_diff": parity.max_weight_abs_diff,
        }
    finally:
        pipeline.close()


def run_bench_command(items: int = 500, batches: int = 10) -> dict[str, object]:
    """Run tracemalloc bounded-memory and throughput benchmark."""
    reconciler = YieldReconcilerService()
    result = reconciler.run_memory_benchmark(items=items, batches=batches)
    return {
        "command": "bench",
        "status": "ok",
        **result.to_dict(),
    }


def run_fault_replay_command(sample_path: str | None = None) -> dict[str, object]:
    """Run multi-topology parity, stale-epoch, retraction, and rollback fault replay."""
    pipeline = ExtractionAlignmentPipeline(db_path=":memory:")
    try:
        path = Path(sample_path) if sample_path else _default_sample_path()
        if path.exists():
            payload = pipeline.load_sample_payload(path)
            readings = pipeline.feed.parse_readings(payload)
            cutoff = int(payload["window_cutoff_ms"])
        else:
            readings = pipeline.reconciler.synthesize_readings(16)
            cutoff = readings[-1].sample_ts_ms + 1000

        report = pipeline.reconciler.run_fault_replay(
            readings=readings,
            window_cutoff_ms=cutoff,
        )
        return {
            "command": "fault-replay",
            "status": "ok"
            if (
                report.parity_passed
                and report.stale_epoch_blocked
                and report.late_retraction_exact
                and report.rollback_isolated_accumulator
                and report.idempotent_replay_verified
            )
            else "failed",
            **report.to_dict(),
        }
    finally:
        pipeline.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scfe_oil_yield",
        description="Supercritical CO2 essential oil yield numerical alignment CLI",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_demo = sub.add_parser("demo", help="Run alignment demonstration with JSON diagnostics")
    p_demo.add_argument("--sample", default=None, help="Optional JSON telemetry file path")

    p_bench = sub.add_parser("bench", help="Run throughput and tracemalloc memory probe")
    p_bench.add_argument("--items", type=int, default=500, help="Number of vessel readings")
    p_bench.add_argument("--batches", type=int, default=10, help="Number of micro slices")

    p_fault = sub.add_parser("fault-replay", help="Replay topology parity and ledger fault drills")
    p_fault.add_argument("--sample", default=None, help="Optional JSON telemetry file path")

    p_serve = sub.add_parser("serve", help="Start pure-stdlib ThreadingHTTPServer API")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host")
    p_serve.add_argument("--port", type=int, default=8080, help="Bind port")
    p_serve.add_argument(
        "--db-path",
        default=os.environ.get("SCFE_DB_PATH", ":memory:"),
        help="SQLite WAL checkpoint file path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "demo":
        output = run_demo_command(sample_path=args.sample)
        print(json.dumps(output, indent=2, ensure_ascii=False))
        return 0

    if args.subcommand == "bench":
        output = run_bench_command(items=args.items, batches=args.batches)
        print(json.dumps(output, indent=2, ensure_ascii=False))
        return 0

    if args.subcommand == "fault-replay":
        output = run_fault_replay_command(sample_path=args.sample)
        print(json.dumps(output, indent=2, ensure_ascii=False))
        return 0 if output["status"] == "ok" else 1

    if args.subcommand == "serve":
        pipeline = ExtractionAlignmentPipeline(db_path=args.db_path)
        server = create_http_server(args.host, args.port, pipeline)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
