"""SQLite WAL store for annotation revisions, idempotent mutation events, and report citations."""

from __future__ import annotations

import functools
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from .contracts import (
    CitationInvalidAtCommitError,
    InvalidAnnotationTransitionError,
    StaleLabelConflictError,
)


class AnnotationGovernanceStore:
    """Persists annotation lifecycle and report references with SERIALIZABLE write transactions."""

    def __init__(self, db_path: str | Path) -> None:
        self.requested_path = str(db_path)
        self.fallback_mode = "DISK_WAL"
        self.warning = ""
        self._conn = self._open_connection(self.requested_path)
        # One connection per store; the RLock serializes in-process writers so BEGIN IMMEDIATE
        # is never re-entered while another thread still holds an open transaction.
        self._tx_lock = threading.RLock()
        self._init_schema()

    def _transactional(method):  # type: ignore[no-untyped-def]
        @functools.wraps(method)
        def wrapper(self, *args: Any, **kwargs: Any) -> Any:
            with self._tx_lock:
                return method(self, *args, **kwargs)

        return wrapper

    def _open_connection(self, db_path: str) -> sqlite3.Connection:
        if db_path == ":memory:":
            self.fallback_mode = "MEMORY_DIRECT"
            conn = sqlite3.connect(":memory:", check_same_thread=False)
            conn.row_factory = sqlite3.Row
            return conn
        target = Path(db_path)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(target), timeout=5.0, isolation_level=None, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=3000;")
            return conn
        except (OSError, sqlite3.Error) as exc:
            self.fallback_mode = "MEMORY_FALLBACK"
            self.warning = f"DB_PATH_UNWRITABLE_FALLBACK: {exc}"
            conn = sqlite3.connect(":memory:", isolation_level=None, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            return conn

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS eval_annotation_ledger (
                query_id TEXT PRIMARY KEY,
                revision INTEGER NOT NULL,
                lifecycle TEXT NOT NULL,
                grades_json TEXT NOT NULL,
                stratum_tag TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                note TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS eval_annotation_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                idempotency_key TEXT NOT NULL UNIQUE,
                query_id TEXT NOT NULL,
                operation TEXT NOT NULL,
                from_revision INTEGER NOT NULL,
                to_revision INTEGER NOT NULL,
                payload_digest TEXT NOT NULL,
                actor TEXT NOT NULL,
                recorded_at_utc TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS eval_comparison_reports (
                report_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                k INTEGER NOT NULL,
                baseline_edition_id TEXT NOT NULL,
                candidate_edition_id TEXT NOT NULL,
                annotation_digest TEXT NOT NULL,
                report_json TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                invalidated_reason TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS eval_report_citations (
                report_id TEXT NOT NULL,
                query_id TEXT NOT NULL,
                label_revision INTEGER NOT NULL,
                stratum_tag TEXT NOT NULL,
                PRIMARY KEY (report_id, query_id)
            );
            CREATE INDEX IF NOT EXISTS idx_citations_query ON eval_report_citations(query_id);
            """
        )

    def close(self) -> None:
        self._conn.close()

    @property
    def transaction_lock(self) -> threading.RLock:
        """RLock guarding every write transaction; reentrant for nested service-level scopes."""
        return self._tx_lock

    def _rollback_safely(self) -> None:
        try:
            self._conn.execute("ROLLBACK;")
        except sqlite3.OperationalError:
            pass

    # ------------------------------------------------------------------ reads
    def get_annotation(self, query_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT query_id, revision, lifecycle, grades_json, stratum_tag, idempotency_key, note, "
            "created_at_utc, updated_at_utc FROM eval_annotation_ledger WHERE query_id = ?",
            (query_id,),
        ).fetchone()
        if row is None:
            return None
        data = dict(row)
        data["relevant_grades"] = json.loads(str(data.pop("grades_json")))
        return data

    def list_annotations(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT query_id, revision, lifecycle, grades_json, stratum_tag, idempotency_key, note, "
            "created_at_utc, updated_at_utc FROM eval_annotation_ledger ORDER BY query_id ASC"
        ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            data = dict(row)
            data["relevant_grades"] = json.loads(str(data.pop("grades_json")))
            out.append(data)
        return out

    def get_event(self, idempotency_key: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT idempotency_key, query_id, operation, from_revision, to_revision, payload_digest, "
            "actor, recorded_at_utc FROM eval_annotation_events WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        return dict(row) if row is not None else None

    def list_reports(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT report_id, status, k, baseline_edition_id, candidate_edition_id, annotation_digest, "
            "created_at_utc, invalidated_reason FROM eval_comparison_reports ORDER BY created_at_utc ASC"
        ).fetchall()
        return [dict(r) for r in rows]

    def get_report_row(self, report_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT report_id, status, k, baseline_edition_id, candidate_edition_id, annotation_digest, "
            "report_json, created_at_utc, invalidated_reason FROM eval_comparison_reports WHERE report_id = ?",
            (report_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def get_citations(self, report_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT report_id, query_id, label_revision, stratum_tag FROM eval_report_citations "
            "WHERE report_id = ? ORDER BY query_id ASC",
            (report_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def reports_citing_query(self, query_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT r.report_id, r.status, c.label_revision, c.stratum_tag "
            "FROM eval_report_citations c JOIN eval_comparison_reports r ON r.report_id = c.report_id "
            "WHERE c.query_id = ? ORDER BY r.report_id ASC",
            (query_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    # ---------------------------------------------------------------- writes
    @_transactional
    def upsert_annotation_tx(
        self,
        query_id: str,
        relevant_grades: dict[str, float],
        stratum_tag: str,
        idempotency_key: str,
        actor: str,
        note: str,
        timestamp_utc: str,
        payload_digest: str,
    ) -> dict[str, Any]:
        """Insert the first revision or append a correction; whole call runs under one IMMEDIATE tx."""
        grades_json = json.dumps(relevant_grades, ensure_ascii=False, sort_keys=True)
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            existing = self._conn.execute(
                "SELECT to_revision AS revision FROM eval_annotation_events WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                raise _ReplaySignal(
                    {"replayed": True, "query_id": query_id, "revision": int(existing["revision"])}
                )

            row = self._conn.execute(
                "SELECT revision, lifecycle FROM eval_annotation_ledger WHERE query_id = ?",
                (query_id,),
            ).fetchone()
            if row is None:
                from_rev, new_rev, lifecycle = 0, 1, "ACTIVE"
                self._conn.execute(
                    """
                    INSERT INTO eval_annotation_ledger (
                        query_id, revision, lifecycle, grades_json, stratum_tag, idempotency_key,
                        note, created_at_utc, updated_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (query_id, new_rev, lifecycle, grades_json, stratum_tag, idempotency_key,
                     note, timestamp_utc, timestamp_utc),
                )
            else:
                from_rev = int(row["revision"])
                if str(row["lifecycle"]) == "WITHDRAWN":
                    raise _rollback_error(
                        InvalidAnnotationTransitionError(
                            "ANNOTATION_WITHDRAWN",
                            f"Cannot correct withdrawn annotation for query {query_id}",
                        )
                    )
                new_rev = from_rev + 1
                lifecycle = "ACTIVE"
                self._conn.execute(
                    """
                    UPDATE eval_annotation_ledger
                    SET revision = ?, lifecycle = 'ACTIVE', grades_json = ?, stratum_tag = ?,
                        idempotency_key = ?, note = ?, updated_at_utc = ?
                    WHERE query_id = ? AND revision = ?
                    """,
                    (new_rev, grades_json, stratum_tag, idempotency_key, note,
                     timestamp_utc, query_id, from_rev),
                )

            self._insert_event(
                idempotency_key, query_id, "CORRECT", from_rev, new_rev, payload_digest, actor, timestamp_utc
            )
            invalidated = self._invalidate_reports_for_query(query_id, reason_suffix="CORRECTION", ts=timestamp_utc)
            self._conn.execute("COMMIT;")
            return {
                "replayed": False,
                "query_id": query_id,
                "revision": new_rev,
                "lifecycle": lifecycle,
                "invalidated_report_ids": invalidated,
            }
        except _ReplaySignal as signal:
            self._rollback_safely()
            return signal.result
        except _RollbackSignal as signal:
            self._rollback_safely()
            raise signal.cause from signal.cause
        except Exception:
            self._rollback_safely()
            raise

    @_transactional
    def withdraw_annotation_tx(
        self,
        query_id: str,
        idempotency_key: str,
        actor: str,
        note: str,
        timestamp_utc: str,
        payload_digest: str,
    ) -> dict[str, Any]:
        """Mark an annotation WITHDRAWN and synchronously invalidate every report citing it."""
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            existing = self._conn.execute(
                "SELECT to_revision AS revision FROM eval_annotation_events WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                raise _ReplaySignal(
                    {"replayed": True, "query_id": query_id, "revision": int(existing["revision"])}
                )

            row = self._conn.execute(
                "SELECT revision, lifecycle FROM eval_annotation_ledger WHERE query_id = ?",
                (query_id,),
            ).fetchone()
            if row is None:
                raise _rollback_error(
                    InvalidAnnotationTransitionError(
                        "UNKNOWN_ANNOTATION", f"Cannot withdraw unknown annotation for query {query_id}"
                    )
                )
            from_rev = int(row["revision"])
            if str(row["lifecycle"]) == "WITHDRAWN":
                raise _rollback_error(
                    InvalidAnnotationTransitionError(
                        "ALREADY_WITHDRAWN", f"Annotation for query {query_id} is already withdrawn"
                    )
                )
            updated = self._conn.execute(
                "UPDATE eval_annotation_ledger SET lifecycle = 'WITHDRAWN', idempotency_key = ?, "
                "note = ?, updated_at_utc = ? WHERE query_id = ? AND revision = ?",
                (idempotency_key, note, timestamp_utc, query_id, from_rev),
            )
            if updated.rowcount != 1:
                raise StaleLabelConflictError(from_rev, from_rev, query_id)
            self._insert_event(
                idempotency_key, query_id, "WITHDRAW", from_rev, from_rev, payload_digest, actor, timestamp_utc
            )
            invalidated = self._invalidate_reports_for_query(query_id, reason_suffix="WITHDRAWAL", ts=timestamp_utc)
            self._conn.execute("COMMIT;")
            return {
                "replayed": False,
                "query_id": query_id,
                "revision": from_rev,
                "lifecycle": "WITHDRAWN",
                "invalidated_report_ids": invalidated,
            }
        except _ReplaySignal as signal:
            self._rollback_safely()
            return signal.result
        except _RollbackSignal as signal:
            self._rollback_safely()
            raise signal.cause from signal.cause
        except Exception:
            self._rollback_safely()
            raise

    @_transactional
    def publish_report_tx(
        self,
        report_id: str,
        k: int,
        baseline_edition_id: str,
        candidate_edition_id: str,
        annotation_digest: str,
        report_json: str,
        citations: list[dict[str, Any]],
        timestamp_utc: str,
        observed_snapshots: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Publish a report only if every batch query's annotation matches its scoring-time snapshot.

        The snapshot covers non-citable queries as well, so a withdrawal landing between scoring
        and this commit is detected even when the query never entered the citation table.
        """
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            if self._conn.execute(
                "SELECT 1 FROM eval_comparison_reports WHERE report_id = ?", (report_id,)
            ).fetchone() is not None:
                raise _rollback_error(
                    InvalidAnnotationTransitionError(
                        "DUPLICATE_REPORT_ID", f"Report {report_id} already exists"
                    )
                )

            snapshots = observed_snapshots if observed_snapshots is not None else list(citations)
            stale: list[dict[str, Any]] = []
            for snap in snapshots:
                query_id = str(snap["query_id"])
                observed_rev = int(snap["label_revision"])
                observed_lifecycle = str(snap["lifecycle"])
                row = self._conn.execute(
                    "SELECT revision, lifecycle FROM eval_annotation_ledger WHERE query_id = ?",
                    (query_id,),
                ).fetchone()
                actual_rev = None if row is None else int(row["revision"])
                actual_lifecycle = None if row is None else str(row["lifecycle"])

                if observed_lifecycle == "MISSING":
                    # Unlabeled at scoring time: acceptable only if it stays unlabeled at commit.
                    drifted = row is not None
                elif observed_lifecycle != "ACTIVE":
                    # Explicitly withdrawn before scoring vetoes the whole publication.
                    drifted = True
                else:
                    # Active annotation must be byte-for-byte unchanged at commit.
                    drifted = actual_lifecycle != observed_lifecycle or actual_rev != observed_rev

                if drifted:
                    stale.append(
                        {
                            "query_id": query_id,
                            "cited_revision": observed_rev,
                            "observed_lifecycle": observed_lifecycle,
                            "actual_revision": actual_rev,
                            "actual_lifecycle": actual_lifecycle,
                        }
                    )
            if stale:
                raise _rollback_error(
                    CitationInvalidAtCommitError(stale)
                )

            self._conn.execute(
                """
                INSERT INTO eval_comparison_reports (
                    report_id, status, k, baseline_edition_id, candidate_edition_id,
                    annotation_digest, report_json, created_at_utc, invalidated_reason
                ) VALUES (?, 'PUBLISHED', ?, ?, ?, ?, ?, ?, '')
                """,
                (report_id, k, baseline_edition_id, candidate_edition_id,
                 annotation_digest, report_json, timestamp_utc),
            )
            self._conn.executemany(
                "INSERT INTO eval_report_citations (report_id, query_id, label_revision, stratum_tag) "
                "VALUES (?, ?, ?, ?)",
                [
                    (report_id, str(c["query_id"]), int(c["label_revision"]), str(c["stratum_tag"]))
                    for c in citations
                ],
            )
            self._conn.execute("COMMIT;")
            return {"report_id": report_id, "status": "PUBLISHED", "stale_citations": []}
        except _RollbackSignal as signal:
            self._rollback_safely()
            raise signal.cause from signal.cause
        except Exception:
            self._rollback_safely()
            raise

    # ------------------------------------------------------------- internals
    def _insert_event(
        self,
        idempotency_key: str,
        query_id: str,
        operation: str,
        from_rev: int,
        to_rev: int,
        payload_digest: str,
        actor: str,
        timestamp_utc: str,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO eval_annotation_events (
                idempotency_key, query_id, operation, from_revision, to_revision,
                payload_digest, actor, recorded_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (idempotency_key, query_id, operation, from_rev, to_rev, payload_digest, actor, timestamp_utc),
        )

    def _invalidate_reports_for_query(self, query_id: str, reason_suffix: str, ts: str) -> list[str]:
        rows = self._conn.execute(
            "SELECT DISTINCT r.report_id FROM eval_comparison_reports r "
            "JOIN eval_report_citations c ON c.report_id = r.report_id "
            "WHERE c.query_id = ? AND r.status = 'PUBLISHED'",
            (query_id,),
        ).fetchall()
        invalidated: list[str] = []
        reason = f"LABEL_{reason_suffix}:{query_id}"
        for row in rows:
            report_id = str(row["report_id"])
            self._conn.execute(
                "UPDATE eval_comparison_reports SET status = 'INVALIDATED', invalidated_reason = ? "
                "WHERE report_id = ? AND status = 'PUBLISHED'",
                (reason, report_id),
            )
            invalidated.append(report_id)
        return invalidated


class _RollbackSignal(Exception):
    """Internal carrier so domain errors still trigger a clean ROLLBACK inside one except block."""

    def __init__(self, cause: Exception) -> None:
        self.cause = cause
        super().__init__(str(cause))


class _ReplaySignal(Exception):
    """Internal carrier for idempotent replays so ROLLBACK happens in exactly one place."""

    def __init__(self, result: dict[str, Any]) -> None:
        self.result = result
        super().__init__("idempotent replay")


def _rollback_error(cause: Exception) -> _RollbackSignal:
    return _RollbackSignal(cause)
