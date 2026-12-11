"""SQLite WAL checkpoint log with optimistic locking, retraction, and rollback."""

from __future__ import annotations

from decimal import Decimal, localcontext
import hashlib
import sqlite3
import threading
import time

from .contracts import (
    CommitResult,
    EpochCheckpoint,
    RetractionAuditRecord,
    RollbackResult,
    VesselCommitRecord,
)

DECIMAL_PRECISION = 34


def _format_dec(value: Decimal) -> str:
    if value == 0:
        return "0"
    text = format(value.normalize(), "f")
    return (text.rstrip("0").rstrip(".") if "." in text else text) or "0"


def _dec_op(lhs: str, rhs: str, sign: int) -> str:
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        return _format_dec(Decimal(lhs) + Decimal(sign) * Decimal(rhs))


def _now_ms() -> int:
    return int(time.time() * 1000)


class ExtractCheckpointLog:
    """Transactional SQLite WAL checkpoint store for vessel yield epochs."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            db_path, timeout=10.0, isolation_level=None, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        self._initialize_schema()

    def _initialize_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                self._conn.execute(
                    "CREATE TABLE IF NOT EXISTS extract_epochs ("
                    "epoch_id INTEGER PRIMARY KEY, generation INTEGER NOT NULL, status TEXT NOT NULL,"
                    "active_yield_sum_str TEXT NOT NULL, active_weight_sum_str TEXT NOT NULL,"
                    "active_sample_count INTEGER NOT NULL, gradient_norm REAL NOT NULL,"
                    "state_digest TEXT NOT NULL, created_at_ms INTEGER NOT NULL);"
                )
                self._conn.execute(
                    "CREATE TABLE IF NOT EXISTS vessel_commits ("
                    "commit_id INTEGER PRIMARY KEY AUTOINCREMENT, idempotency_key TEXT NOT NULL UNIQUE,"
                    "epoch_id INTEGER NOT NULL, generation INTEGER NOT NULL, vessel_id TEXT NOT NULL,"
                    "sample_count INTEGER NOT NULL, yield_delta_str TEXT NOT NULL,"
                    "weight_delta_str TEXT NOT NULL, retracted INTEGER NOT NULL DEFAULT 0,"
                    "created_at_ms INTEGER NOT NULL);"
                )
                self._conn.execute(
                    "CREATE TABLE IF NOT EXISTS retraction_audit ("
                    "retraction_id INTEGER PRIMARY KEY AUTOINCREMENT, commit_id INTEGER NOT NULL,"
                    "vessel_id TEXT NOT NULL, previous_epoch INTEGER NOT NULL, new_epoch INTEGER NOT NULL,"
                    "new_generation INTEGER NOT NULL, reason TEXT NOT NULL,"
                    "retracted_yield_str TEXT NOT NULL, retracted_weight_str TEXT NOT NULL,"
                    "created_at_ms INTEGER NOT NULL);"
                )
                if self._conn.execute("SELECT COUNT(*) AS cnt FROM extract_epochs;").fetchone()["cnt"] == 0:
                    digest = self._compute_digest(0, 0, "0", "0", 0)
                    self._conn.execute(
                        "INSERT INTO extract_epochs VALUES (0, 0, 'active', '0', '0', 0, 0.0, ?, ?);",
                        (digest, _now_ms()),
                    )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _compute_digest(self, epoch_id: int, generation: int, y_sum: str, w_sum: str, count: int) -> str:
        raw = f"{epoch_id}:{generation}:{y_sum}:{w_sum}:{count}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def _row_to_epoch(self, row: sqlite3.Row) -> EpochCheckpoint:
        return EpochCheckpoint(
            epoch_id=int(row["epoch_id"]),
            generation=int(row["generation"]),
            status=str(row["status"]),
            active_yield_sum_str=str(row["active_yield_sum_str"]),
            active_weight_sum_str=str(row["active_weight_sum_str"]),
            active_sample_count=int(row["active_sample_count"]),
            gradient_norm=float(row["gradient_norm"]),
            state_digest=str(row["state_digest"]),
            created_at_ms=int(row["created_at_ms"]),
        )

    def _max_gen(self) -> int:
        return int(self._conn.execute("SELECT COALESCE(MAX(generation), 0) AS g FROM extract_epochs;").fetchone()["g"])

    def _active_head(self) -> EpochCheckpoint:
        row = self._conn.execute(
            "SELECT * FROM extract_epochs WHERE status = 'active' ORDER BY epoch_id DESC LIMIT 1;"
        ).fetchone()
        return self._row_to_epoch(row)

    def current_head(self) -> EpochCheckpoint:
        """Return the highest active extraction epoch checkpoint."""
        with self._lock:
            return self._active_head()

    def current_generation(self) -> int:
        """Return the monotonically increasing generation fence."""
        with self._lock:
            return self._max_gen()

    def commit_vessel_batch(
        self,
        idempotency_key: str,
        expected_epoch: int,
        vessel_id: str,
        sample_count: int,
        yield_delta_str: str,
        weight_delta_str: str,
        gradient_norm: float = 0.0,
        state_digest: str | None = None,
    ) -> CommitResult:
        """Atomically commit a vessel shard delta under optimistic epoch locking."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM vessel_commits WHERE idempotency_key = ?;", (idempotency_key,)
                ).fetchone()
                if existing is not None:
                    self._conn.execute("COMMIT;")
                    return CommitResult(
                        True, True, int(existing["epoch_id"]), int(existing["generation"]),
                        int(existing["commit_id"]), "idempotent_replay",
                    )

                head = self._active_head()
                if head.epoch_id != expected_epoch:
                    self._conn.execute("ROLLBACK;")
                    return CommitResult(
                        False, False, head.epoch_id, self._max_gen(), None,
                        f"epoch_mismatch: expected={expected_epoch}, active={head.epoch_id}",
                    )

                next_epoch, next_gen = head.epoch_id + 1, self._max_gen() + 1
                new_yield = _dec_op(head.active_yield_sum_str, yield_delta_str, +1)
                new_weight = _dec_op(head.active_weight_sum_str, weight_delta_str, +1)
                new_count = head.active_sample_count + int(sample_count)
                digest = state_digest or self._compute_digest(next_epoch, next_gen, new_yield, new_weight, new_count)
                now = _now_ms()
                self._conn.execute(
                    "INSERT OR REPLACE INTO extract_epochs VALUES (?, ?, 'active', ?, ?, ?, ?, ?, ?);",
                    (next_epoch, next_gen, new_yield, new_weight, new_count, float(gradient_norm), digest, now),
                )
                with localcontext() as ctx:
                    ctx.prec = DECIMAL_PRECISION
                    y_norm = _format_dec(Decimal(yield_delta_str))
                    w_norm = _format_dec(Decimal(weight_delta_str))
                cur = self._conn.execute(
                    "INSERT INTO vessel_commits (idempotency_key, epoch_id, generation, vessel_id,"
                    "sample_count, yield_delta_str, weight_delta_str, retracted, created_at_ms)"
                    "VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?);",
                    (idempotency_key, next_epoch, next_gen, vessel_id, int(sample_count), y_norm, w_norm, now),
                )
                commit_id = int(cur.lastrowid)
                self._conn.execute("COMMIT;")
                return CommitResult(True, False, next_epoch, next_gen, commit_id)
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def retract_vessel_commit(self, commit_id: int, reason: str) -> RetractionAuditRecord:
        """Retract a previously committed late vessel shard and bump generation."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                row = self._conn.execute("SELECT * FROM vessel_commits WHERE commit_id = ?;", (commit_id,)).fetchone()
                if row is None:
                    raise KeyError(f"commit_id {commit_id} not found")
                if int(row["retracted"]) == 1:
                    raise ValueError(f"commit_id {commit_id} already retracted")

                head = self._active_head()
                next_epoch, next_gen = head.epoch_id + 1, self._max_gen() + 1
                ry, rw, rc = str(row["yield_delta_str"]), str(row["weight_delta_str"]), int(row["sample_count"])
                ny = _dec_op(head.active_yield_sum_str, ry, -1)
                nw = _dec_op(head.active_weight_sum_str, rw, -1)
                nc = max(0, head.active_sample_count - rc)
                digest = self._compute_digest(next_epoch, next_gen, ny, nw, nc)
                now = _now_ms()

                self._conn.execute("UPDATE vessel_commits SET retracted = 1 WHERE commit_id = ?;", (commit_id,))
                self._conn.execute(
                    "INSERT OR REPLACE INTO extract_epochs VALUES (?, ?, 'active', ?, ?, ?, 0.0, ?, ?);",
                    (next_epoch, next_gen, ny, nw, nc, digest, now),
                )
                cur = self._conn.execute(
                    "INSERT INTO retraction_audit (commit_id, vessel_id, previous_epoch, new_epoch,"
                    "new_generation, reason, retracted_yield_str, retracted_weight_str, created_at_ms)"
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);",
                    (commit_id, str(row["vessel_id"]), head.epoch_id, next_epoch, next_gen, reason, ry, rw, now),
                )
                self._conn.execute("COMMIT;")
                return RetractionAuditRecord(
                    int(cur.lastrowid), commit_id, str(row["vessel_id"]), head.epoch_id,
                    next_epoch, next_gen, reason, ry, rw, now,
                )
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def rollback_to_epoch(self, target_epoch: int, reason: str = "manual_rollback") -> RollbackResult:
        """Roll back ledger to target_epoch while incrementing the generation fence."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                head = self._active_head()
                if target_epoch < 0 or target_epoch > head.epoch_id:
                    raise ValueError(f"target_epoch {target_epoch} out of range [0, {head.epoch_id}]")
                target = self._conn.execute("SELECT * FROM extract_epochs WHERE epoch_id = ?;", (target_epoch,)).fetchone()
                if target is None:
                    raise KeyError(f"target_epoch {target_epoch} not found")

                next_gen = self._max_gen() + 1
                inv = int(self._conn.execute(
                    "SELECT COUNT(*) AS cnt FROM vessel_commits WHERE epoch_id > ? AND retracted = 0;", (target_epoch,)
                ).fetchone()["cnt"])
                self._conn.execute("UPDATE extract_epochs SET status = 'rolled_back' WHERE epoch_id > ?;", (target_epoch,))
                self._conn.execute("UPDATE vessel_commits SET retracted = 1 WHERE epoch_id > ?;", (target_epoch,))

                ry = str(target["active_yield_sum_str"])
                rw = str(target["active_weight_sum_str"])
                rc = int(target["active_sample_count"])
                digest = self._compute_digest(target_epoch, next_gen, ry, rw, rc)
                now = _now_ms()
                self._conn.execute(
                    "UPDATE extract_epochs SET status = 'active', generation = ?, state_digest = ?, created_at_ms = ? WHERE epoch_id = ?;",
                    (next_gen, digest, now, target_epoch),
                )
                self._conn.execute(
                    "INSERT INTO retraction_audit (commit_id, vessel_id, previous_epoch, new_epoch,"
                    "new_generation, reason, retracted_yield_str, retracted_weight_str, created_at_ms)"
                    "VALUES (0, 'ALL_VESSELS', ?, ?, ?, ?, ?, ?, ?);",
                    (head.epoch_id, target_epoch, next_gen, reason,
                     _dec_op(head.active_yield_sum_str, ry, -1), _dec_op(head.active_weight_sum_str, rw, -1), now),
                )
                self._conn.execute("COMMIT;")
                return RollbackResult(head.epoch_id, target_epoch, next_gen, inv, ry, rw, rc)
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def list_epochs(self, limit: int = 50) -> list[EpochCheckpoint]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM extract_epochs ORDER BY epoch_id DESC LIMIT ?;", (limit,)).fetchall()
            return [self._row_to_epoch(r) for r in rows]

    def list_commits(self, active_only: bool = False) -> list[VesselCommitRecord]:
        with self._lock:
            sql = "SELECT * FROM vessel_commits" + (" WHERE retracted = 0" if active_only else "") + " ORDER BY commit_id ASC;"
            return [
                VesselCommitRecord(
                    int(r["commit_id"]), str(r["idempotency_key"]), int(r["epoch_id"]), int(r["generation"]),
                    str(r["vessel_id"]), int(r["sample_count"]), str(r["yield_delta_str"]),
                    str(r["weight_delta_str"]), bool(r["retracted"]), int(r["created_at_ms"]),
                )
                for r in self._conn.execute(sql).fetchall()
            ]

    def list_retractions(self, limit: int = 50) -> list[RetractionAuditRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM retraction_audit ORDER BY retraction_id DESC LIMIT ?;", (limit,)).fetchall()
            return [
                RetractionAuditRecord(
                    int(r["retraction_id"]), int(r["commit_id"]), str(r["vessel_id"]), int(r["previous_epoch"]),
                    int(r["new_epoch"]), int(r["new_generation"]), str(r["reason"]),
                    str(r["retracted_yield_str"]), str(r["retracted_weight_str"]), int(r["created_at_ms"]),
                )
                for r in rows
            ]
