"""SQLite WAL persistence ledger with BEGIN IMMEDIATE optimistic version locking."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path


class OptimisticLockError(RuntimeError):
    """Raised inside SQLite transactions when expected version_seq mismatches current row."""

    def __init__(self, expected_version: int, actual_version: int, edition_id: str) -> None:
        self.expected_version = expected_version
        self.actual_version = actual_version
        self.edition_id = edition_id
        super().__init__(
            f"[STALE_VERSION_CONFLICT] edition={edition_id} expected={expected_version} actual={actual_version}"
        )


class ClothRolloutSqliteStore:
    """Manages cloth dictionary editions, events, and active snapshots in SQLite WAL mode."""

    def __init__(self, db_path: str | Path) -> None:
        self.requested_path = str(db_path)
        self.fallback_mode = "DISK_WAL"
        self.warning = ""
        self._conn = self._open_connection(self.requested_path)
        self._init_schema()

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
            CREATE TABLE IF NOT EXISTS cloth_edition_ledger (
                slot_key TEXT PRIMARY KEY,
                active_edition_id TEXT NOT NULL,
                version_seq INTEGER NOT NULL,
                config_hash TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS cloth_rollout_snapshots (
                edition_id TEXT PRIMARY KEY,
                version_seq INTEGER NOT NULL,
                status TEXT NOT NULL,
                canary_percent INTEGER NOT NULL,
                config_hash TEXT NOT NULL,
                payload_digest TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                author TEXT NOT NULL,
                notes TEXT NOT NULL,
                created_at_utc TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS cloth_edition_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                edition_id TEXT NOT NULL,
                from_status TEXT NOT NULL,
                to_status TEXT NOT NULL,
                version_seq INTEGER NOT NULL,
                config_hash TEXT NOT NULL,
                actor TEXT NOT NULL,
                reason TEXT NOT NULL,
                recorded_at_utc TEXT NOT NULL
            );
            """
        )

    def close(self) -> None:
        self._conn.close()

    def get_ledger_state(self) -> dict[str, object] | None:
        row = self._conn.execute(
            "SELECT slot_key, active_edition_id, version_seq, config_hash, updated_at_utc "
            "FROM cloth_edition_ledger WHERE slot_key = 'PRIMARY'"
        ).fetchone()
        return dict(row) if row is not None else None

    def get_edition(self, edition_id: str) -> dict[str, object] | None:
        row = self._conn.execute(
            "SELECT edition_id, version_seq, status, canary_percent, config_hash, payload_digest, "
            "payload_json, author, notes, created_at_utc FROM cloth_rollout_snapshots WHERE edition_id = ?",
            (edition_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def list_editions(self) -> list[dict[str, object]]:
        rows = self._conn.execute(
            "SELECT edition_id, version_seq, status, canary_percent, config_hash, payload_digest, "
            "author, notes, created_at_utc FROM cloth_rollout_snapshots ORDER BY version_seq ASC"
        ).fetchall()
        return [dict(r) for r in rows]

    def list_events(self) -> list[dict[str, object]]:
        rows = self._conn.execute(
            "SELECT event_id, edition_id, from_status, to_status, version_seq, config_hash, "
            "actor, reason, recorded_at_utc FROM cloth_edition_events ORDER BY event_id ASC"
        ).fetchall()
        return [dict(r) for r in rows]

    def insert_draft_tx(
        self,
        edition_id: str,
        expected_version: int,
        config_hash: str,
        payload_digest: str,
        payload_dict: dict[str, object],
        author: str,
        notes: str,
        timestamp_utc: str,
    ) -> dict[str, object]:
        payload_json = json.dumps(payload_dict, ensure_ascii=False, sort_keys=True)
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            ledger = self._conn.execute(
                "SELECT version_seq, active_edition_id FROM cloth_edition_ledger WHERE slot_key = 'PRIMARY'"
            ).fetchone()
            current_ver = int(ledger["version_seq"]) if ledger is not None else 0
            if expected_version != current_ver:
                raise OptimisticLockError(expected_version, current_ver, edition_id)

            new_ver = current_ver + 1
            self._conn.execute(
                """
                INSERT INTO cloth_rollout_snapshots (
                    edition_id, version_seq, status, canary_percent, config_hash,
                    payload_digest, payload_json, author, notes, created_at_utc
                ) VALUES (?, ?, 'DRAFT', 0, ?, ?, ?, ?, ?, ?)
                """,
                (edition_id, new_ver, config_hash, payload_digest, payload_json, author, notes, timestamp_utc),
            )
            if ledger is None:
                self._conn.execute(
                    """
                    INSERT INTO cloth_edition_ledger (
                        slot_key, active_edition_id, version_seq, config_hash, updated_at_utc
                    ) VALUES ('PRIMARY', ?, ?, ?, ?)
                    """,
                    (edition_id, new_ver, config_hash, timestamp_utc),
                )
            else:
                updated = self._conn.execute(
                    "UPDATE cloth_edition_ledger SET version_seq = ?, updated_at_utc = ? "
                    "WHERE slot_key = 'PRIMARY' AND version_seq = ?",
                    (new_ver, timestamp_utc, current_ver),
                )
                if updated.rowcount != 1:
                    raise OptimisticLockError(expected_version, current_ver, edition_id)

            self._conn.execute(
                """
                INSERT INTO cloth_edition_events (
                    edition_id, from_status, to_status, version_seq, config_hash, actor, reason, recorded_at_utc
                ) VALUES (?, 'NONE', 'DRAFT', ?, ?, ?, ?, ?)
                """,
                (edition_id, new_ver, config_hash, author, notes, timestamp_utc),
            )
            self._conn.execute("COMMIT;")
            return {
                "edition_id": edition_id,
                "version_seq": new_ver,
                "previous_version": current_ver,
                "status": "DRAFT",
                "canary_percent": 0,
                "config_hash": config_hash,
                "payload_digest": payload_digest,
                "created_at_utc": timestamp_utc,
                "author": author,
                "notes": notes,
            }
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def transition_edition_tx(
        self,
        edition_id: str,
        target_status: str,
        canary_percent: int,
        expected_version: int,
        actor: str,
        reason: str,
        timestamp_utc: str,
    ) -> dict[str, object]:
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            ledger = self._conn.execute(
                "SELECT active_edition_id, version_seq, config_hash FROM cloth_edition_ledger WHERE slot_key = 'PRIMARY'"
            ).fetchone()
            if ledger is None:
                raise OptimisticLockError(expected_version, 0, edition_id)
            current_ver = int(ledger["version_seq"])
            if expected_version != current_ver:
                raise OptimisticLockError(expected_version, current_ver, edition_id)

            snap = self._conn.execute(
                "SELECT edition_id, status, config_hash, payload_digest, author, notes, created_at_utc "
                "FROM cloth_rollout_snapshots WHERE edition_id = ?",
                (edition_id,),
            ).fetchone()
            if snap is None:
                raise KeyError(f"Unknown edition_id: {edition_id}")

            prev_status = str(snap["status"])
            new_ver = current_ver + 1
            if target_status == "ACTIVE":
                self._conn.execute(
                    "UPDATE cloth_rollout_snapshots SET status = 'SUPERSEDED', canary_percent = 0 "
                    "WHERE status IN ('ACTIVE', 'CANARY') AND edition_id != ?",
                    (edition_id,),
                )
            self._conn.execute(
                "UPDATE cloth_rollout_snapshots SET status = ?, canary_percent = ?, version_seq = ? "
                "WHERE edition_id = ?",
                (target_status, canary_percent, new_ver, edition_id),
            )
            active_id = edition_id if target_status in {"ACTIVE", "CANARY"} else str(ledger["active_edition_id"])
            active_hash = str(snap["config_hash"])
            updated = self._conn.execute(
                "UPDATE cloth_edition_ledger SET active_edition_id = ?, version_seq = ?, config_hash = ?, "
                "updated_at_utc = ? WHERE slot_key = 'PRIMARY' AND version_seq = ?",
                (active_id, new_ver, active_hash, timestamp_utc, current_ver),
            )
            if updated.rowcount != 1:
                raise OptimisticLockError(expected_version, current_ver, edition_id)

            self._conn.execute(
                """
                INSERT INTO cloth_edition_events (
                    edition_id, from_status, to_status, version_seq, config_hash, actor, reason, recorded_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (edition_id, prev_status, target_status, new_ver, active_hash, actor, reason, timestamp_utc),
            )
            self._conn.execute("COMMIT;")
            return {
                "edition_id": edition_id,
                "version_seq": new_ver,
                "previous_version": current_ver,
                "status": target_status,
                "canary_percent": canary_percent,
                "config_hash": active_hash,
                "payload_digest": str(snap["payload_digest"]),
                "created_at_utc": str(snap["created_at_utc"]),
                "author": str(snap["author"]),
                "notes": str(snap["notes"]),
            }
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise
