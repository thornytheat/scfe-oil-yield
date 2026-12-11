"""Unit tests for pure-stdlib HTTP API router, localhost smoke test, and CLI."""

from __future__ import annotations

import io
import json
from pathlib import Path
import threading
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen

from scfe_oil_yield.cli import main as cli_main
from scfe_oil_yield.http_api import ExtractionAPIRouter, create_http_server
from scfe_oil_yield.pipeline import ExtractionAlignmentPipeline


def _sample_commit_body(idem_key: str = "http-k1", expected_epoch: int = 0) -> dict:
    return {
        "idempotency_key": idem_key,
        "expected_epoch": expected_epoch,
        "window_cutoff_ms": 1711958460000,
        "micro_slice_size": 2,
        "readings": [
            {
                "sample_id": "h-01",
                "vessel_id": "kettle-01",
                "sample_ts_ms": 1711958410000,
                "co2_density_kg_m3": 782.4,
                "pressure_mpa": 24.8,
                "separator_temp_k": 318.1,
                "flow_kg_min": 4.2,
                "oil_yield_pct": 1.85,
                "feedstock_kg": 18.5,
            },
            {
                "sample_id": "h-02",
                "vessel_id": "kettle-02",
                "sample_ts_ms": 1711958420000,
                "co2_density_kg_m3": 785.0,
                "pressure_mpa": 25.0,
                "separator_temp_k": 318.4,
                "flow_kg_min": 4.3,
                "oil_yield_pct": 1.91,
                "feedstock_kg": 19.0,
            },
        ],
    }


class TestApiAndCli(unittest.TestCase):
    def test_router_healthz_and_routes(self) -> None:
        pipe = ExtractionAlignmentPipeline(db_path=":memory:")
        router = ExtractionAPIRouter(pipe)
        try:
            code, health = router.dispatch("GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")

            code, routes = router.dispatch("GET", "/routes")
            self.assertEqual(code, 200)
            paths = {r["path"] for r in routes["routes"]}
            self.assertIn("/api/v1/extractors/commit", paths)
            self.assertIn("/api/v1/extractors/epochs", paths)
            self.assertIn("/api/v1/extractors/rollback", paths)
            self.assertIn("/api/v1/extractors/retract", paths)
        finally:
            pipe.close()

    def test_router_commit_epochs_retract_and_rollback(self) -> None:
        pipe = ExtractionAlignmentPipeline(db_path=":memory:")
        router = ExtractionAPIRouter(pipe)
        try:
            body1 = json.dumps(_sample_commit_body("c-1", 0)).encode("utf-8")
            code, res1 = router.dispatch("POST", "/api/v1/extractors/commit", body1)
            self.assertEqual(code, 200)
            self.assertTrue(res1["accepted"])
            commit_id = res1["commit_id"]

            code, ep = router.dispatch("GET", "/api/v1/extractors/epochs?limit=5")
            self.assertEqual(code, 200)
            self.assertEqual(ep["head"]["epoch_id"], 1)

            ret_body = json.dumps({"commit_id": commit_id, "reason": "test_retract"}).encode("utf-8")
            code, ret = router.dispatch("POST", "/api/v1/extractors/retract", ret_body)
            self.assertEqual(code, 200)
            self.assertTrue(ret["retracted"])

            rb_body = json.dumps({"target_epoch": 0, "reason": "test_rb"}).encode("utf-8")
            code, rb = router.dispatch("POST", "/api/v1/extractors/rollback", rb_body)
            self.assertEqual(code, 200)
            self.assertEqual(rb["target_epoch"], 0)
        finally:
            pipe.close()

    def test_router_invalid_json_and_unknown_route(self) -> None:
        pipe = ExtractionAlignmentPipeline(db_path=":memory:")
        router = ExtractionAPIRouter(pipe)
        try:
            code, _ = router.dispatch("POST", "/api/v1/extractors/commit", b"{bad-json")
            self.assertEqual(code, 400)
            code, _ = router.dispatch("GET", "/no-such-route")
            self.assertEqual(code, 404)
        finally:
            pipe.close()

    def test_http_server_ephemeral_port_smoke(self) -> None:
        pipe = ExtractionAlignmentPipeline(db_path=":memory:")
        server = create_http_server("127.0.0.1", 0, pipe)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")

            req = Request(
                f"http://127.0.0.1:{port}/api/v1/extractors/commit",
                data=json.dumps(_sample_commit_body("smoke-1", 0)).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                committed = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(committed["accepted"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            pipe.close()

    def test_cli_demo_outputs_valid_json(self) -> None:
        sample = Path(__file__).resolve().parents[1] / "sample_data" / "lavender_vessel_01.json"
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            rc = cli_main(["demo", "--sample", str(sample)])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["command"], "demo")
        self.assertTrue(parsed["parity_all_match"])

    def test_cli_bench_outputs_throughput_and_memory(self) -> None:
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            rc = cli_main(["bench", "--items", "120", "--batches", "4"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["command"], "bench")
        self.assertGreater(parsed["throughput_items_per_sec"], 0.0)
        self.assertGreater(parsed["peak_memory_kb"], 0.0)

    def test_cli_fault_replay_outputs_all_passed(self) -> None:
        sample = Path(__file__).resolve().parents[1] / "sample_data" / "citrus_vessel_02.json"
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            rc = cli_main(["fault-replay", "--sample", str(sample)])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["status"], "ok")
        self.assertTrue(parsed["parity_passed"])
        self.assertTrue(parsed["late_retraction_exact"])


if __name__ == "__main__":
    unittest.main()
