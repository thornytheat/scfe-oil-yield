"""Pure stdlib ThreadingHTTPServer REST API for supercritical oil yield alignment."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import parse_qs, urlparse

from .pipeline import ExtractionAlignmentPipeline

ROUTES_SPEC = [
    {"method": "GET", "path": "/healthz", "description": "Service liveness and ledger head check"},
    {"method": "GET", "path": "/routes", "description": "List available HTTP endpoints"},
    {"method": "POST", "path": "/api/v1/extractors/commit", "description": "Submit vessel telemetry slice for alignment and WAL commit (single-shot or staged batch piece)"},
    {"method": "POST", "path": "/api/v1/extractors/batches/close", "description": "Finalize a staged multi-shard reporting batch exactly once"},
    {"method": "GET", "path": "/api/v1/extractors/epochs", "description": "Query extraction epochs, commits, and retraction audit"},
    {"method": "POST", "path": "/api/v1/extractors/rollback", "description": "Roll back extraction epochs and isolate stale accumulators"},
    {"method": "POST", "path": "/api/v1/extractors/retract", "description": "Retract a late vessel commit and bump generation fence"},
]


class ExtractionAPIRouter:
    """Framework-free request dispatcher testable directly or via ThreadingHTTPServer."""

    def __init__(self, pipeline: ExtractionAlignmentPipeline) -> None:
        self._pipeline = pipeline

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        upper_method = method.upper()

        if upper_method == "GET" and path == "/healthz":
            head = self._pipeline.ckpt_log.current_head()
            return HTTPStatus.OK, {
                "status": "ok",
                "service": "scfe_oil_yield",
                "active_epoch": head.epoch_id,
                "generation_fence": self._pipeline.ckpt_log.current_generation(),
            }

        if upper_method == "GET" and path == "/routes":
            return HTTPStatus.OK, {"routes": ROUTES_SPEC}

        if upper_method == "GET" and path == "/api/v1/extractors/epochs":
            limit_raw = query.get("limit", ["20"])[0]
            try:
                limit = max(1, min(200, int(limit_raw)))
            except ValueError:
                return HTTPStatus.BAD_REQUEST, {"error": "invalid limit parameter"}
            return HTTPStatus.OK, self._pipeline.get_epochs_snapshot(limit=limit)

        if upper_method == "POST" and path in (
            "/api/v1/extractors/commit",
            "/api/v1/extractors/batches/close",
            "/api/v1/extractors/rollback",
            "/api/v1/extractors/retract",
        ):
            try:
                payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
                if not isinstance(payload, dict):
                    return HTTPStatus.BAD_REQUEST, {"error": "JSON object body required"}
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": f"invalid json: {exc}"}

            if path == "/api/v1/extractors/commit":
                return self._handle_commit(payload)
            if path == "/api/v1/extractors/batches/close":
                return self._handle_batch_close(payload)
            if path == "/api/v1/extractors/rollback":
                return self._handle_rollback(payload)
            return self._handle_retract(payload)

        return HTTPStatus.NOT_FOUND, {"error": f"route not found: {upper_method} {path}"}

    def _handle_commit(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            readings = self._pipeline.feed.parse_readings(payload)
            cutoff = int(payload["window_cutoff_ms"])
            idem_key = str(payload["idempotency_key"])
            expected_epoch = (
                None
                if payload.get("expected_epoch") is None
                else int(payload["expected_epoch"])
            )
            micro_size = int(payload.get("micro_slice_size", 2))
            sub_gen = (
                None
                if payload.get("submission_generation") is None
                else int(payload["submission_generation"])
            )
            batch_id = (
                None if payload.get("batch_id") is None else str(payload["batch_id"])
            )
            finalize = bool(payload.get("finalize", batch_id is None))
        except (KeyError, TypeError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": f"invalid commit payload: {exc}"}

        result = self._pipeline.submit_vessel_batch(
            readings=readings,
            window_cutoff_ms=cutoff,
            idempotency_key=idem_key,
            expected_epoch=expected_epoch,
            micro_slice_size=micro_size,
            submission_generation=sub_gen,
            batch_id=batch_id,
            finalize=finalize,
        )
        status = int(result.pop("receipt_status_code", HTTPStatus.OK if result.get("accepted") else HTTPStatus.CONFLICT))
        return status, result

    def _handle_batch_close(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            batch_id = str(payload["batch_id"])
            idem_key = str(payload["idempotency_key"])
            expected_epoch = (
                None
                if payload.get("expected_epoch") is None
                else int(payload["expected_epoch"])
            )
            micro_size = int(payload.get("micro_slice_size", 2))
            sub_gen = (
                None
                if payload.get("submission_generation") is None
                else int(payload["submission_generation"])
            )
        except (KeyError, TypeError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": f"invalid close payload: {exc}"}

        result = self._pipeline.close_reporting_batch(
            batch_id=batch_id,
            idempotency_key=idem_key,
            expected_epoch=expected_epoch,
            micro_slice_size=micro_size,
            submission_generation=sub_gen,
        )
        status = int(result.pop("receipt_status_code", HTTPStatus.OK if result.get("accepted") else HTTPStatus.CONFLICT))
        return status, result

    def _handle_rollback(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            target_epoch = int(payload["target_epoch"])
            reason = str(payload.get("reason", "api_rollback"))
            result = self._pipeline.rollback_epoch(target_epoch=target_epoch, reason=reason)
            return HTTPStatus.OK, result
        except (KeyError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc)}

    def _handle_retract(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            commit_id = int(payload["commit_id"])
            reason = str(payload.get("reason", "api_retraction"))
            result = self._pipeline.retract_commit(commit_id=commit_id, reason=reason)
            return HTTPStatus.OK, result
        except KeyError as exc:
            return HTTPStatus.NOT_FOUND, {"error": str(exc)}
        except ValueError as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc)}


def create_http_server(
    host: str,
    port: int,
    pipeline: ExtractionAlignmentPipeline,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to the given pipeline and router."""
    router = ExtractionAPIRouter(pipeline)

    class _Handler(BaseHTTPRequestHandler):
        def _respond(self, status_code: int, body: dict[str, Any]) -> None:
            encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(int(status_code))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            status_code, body = router.dispatch("GET", self.path)
            self._respond(status_code, body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            status_code, body = router.dispatch("POST", self.path, raw)
            self._respond(status_code, body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((host, port), _Handler)
