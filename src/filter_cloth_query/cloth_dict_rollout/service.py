"""SQLite WAL rollout controller broadcasting config_hash invalidations to downstream modules."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from filter_cloth_query.acid_swell_guard.service import AcidSwellGuardService
from filter_cloth_query.rollout_sqlite import ClothRolloutSqliteStore, OptimisticLockError
from filter_cloth_query.weave_syn_graph.service import WeaveSynGraphService
from filter_cloth_query.weave_trace_log.service import WeaveTraceLogService

from .contracts import (
    DictionaryEdition,
    EditionStatus,
    InvalidRolloutTransitionError,
    RolloutMutationResult,
    StaleVersionConflictError,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical_digest(payload: dict[str, object]) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


class ClothDictRolloutService:
    """Coordinates optimistic-locked dictionary rollout and downstream cache invalidation."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        syn_graph: WeaveSynGraphService | None = None,
        swell_guard: AcidSwellGuardService | None = None,
        trace_log: WeaveTraceLogService | None = None,
    ) -> None:
        self._store = ClothRolloutSqliteStore(db_path)
        self._syn_graph = syn_graph
        self._swell_guard = swell_guard
        self._trace_log = trace_log

    @property
    def fallback_mode(self) -> str:
        return self._store.fallback_mode

    @property
    def warning(self) -> str:
        return self._store.warning

    def attach_observers(
        self,
        syn_graph: WeaveSynGraphService | None = None,
        swell_guard: AcidSwellGuardService | None = None,
        trace_log: WeaveTraceLogService | None = None,
    ) -> None:
        if syn_graph is not None:
            self._syn_graph = syn_graph
        if swell_guard is not None:
            self._swell_guard = swell_guard
        if trace_log is not None:
            self._trace_log = trace_log

    def close(self) -> None:
        self._store.close()

    def current_status(self) -> dict[str, object]:
        ledger = self._store.get_ledger_state()
        editions = self._store.list_editions()
        return {
            "ledger": ledger,
            "editions_count": len(editions),
            "editions": editions,
            "fallback_mode": self._store.fallback_mode,
            "warning": self._store.warning,
        }

    def get_edition_payload(self, edition_id: str) -> dict[str, object] | None:
        row = self._store.get_edition(edition_id)
        if row is None:
            return None
        return json.loads(str(row["payload_json"]))

    def _broadcast_invalidation(self, new_config_hash: str) -> tuple[str, ...]:
        invalidated: list[str] = []
        if self._syn_graph is not None:
            self._syn_graph.invalidate_cache(new_config_hash=new_config_hash)
            invalidated.append("weave_syn_graph")
        if self._swell_guard is not None:
            self._swell_guard.invalidate_cache(new_config_hash=new_config_hash)
            invalidated.append("acid_swell_guard")
        if self._trace_log is not None:
            self._trace_log.invalidate_cache(new_config_hash=new_config_hash)
            invalidated.append("weave_trace_log")
        return tuple(invalidated)

    @staticmethod
    def _row_to_edition(row: dict[str, object]) -> DictionaryEdition:
        return DictionaryEdition(
            edition_id=str(row["edition_id"]),
            version_seq=int(row["version_seq"]),
            status=EditionStatus(str(row["status"])),
            canary_percent=int(row["canary_percent"]),
            config_hash=str(row["config_hash"]),
            payload_digest=str(row["payload_digest"]),
            created_at_utc=str(row["created_at_utc"]),
            author=str(row["author"]),
            notes=str(row["notes"]),
        )

    def publish_draft(
        self,
        edition_id: str,
        payload: dict[str, object],
        expected_version: int,
        author: str = "process-engineer",
        notes: str = "dictionary draft submission",
        timestamp_utc: str | None = None,
    ) -> RolloutMutationResult:
        if not edition_id.strip():
            raise InvalidRolloutTransitionError("EMPTY_EDITION_ID", "edition_id must be non-empty")
        if self._store.get_edition(edition_id) is not None:
            raise InvalidRolloutTransitionError("DUPLICATE_EDITION_ID", f"Edition {edition_id} already exists")
        ts = timestamp_utc or _utc_now_iso()
        payload_digest = _canonical_digest(payload)
        config_hash = _canonical_digest({"edition_id": edition_id, "payload_digest": payload_digest})
        try:
            row = self._store.insert_draft_tx(
                edition_id=edition_id,
                expected_version=expected_version,
                config_hash=config_hash,
                payload_digest=payload_digest,
                payload_dict=payload,
                author=author,
                notes=notes,
                timestamp_utc=ts,
            )
        except OptimisticLockError as exc:
            raise StaleVersionConflictError(exc.expected_version, exc.actual_version, exc.edition_id) from exc

        return RolloutMutationResult(
            edition=self._row_to_edition(row),
            previous_version=int(row["previous_version"]),
            invalidated_modules=(),
            fallback_mode=self._store.fallback_mode,
            warning=self._store.warning,
        )

    def promote_canary(
        self,
        edition_id: str,
        canary_percent: int,
        expected_version: int,
        actor: str = "release-operator",
        reason: str = "canary traffic ramp",
        timestamp_utc: str | None = None,
    ) -> RolloutMutationResult:
        if not (1 <= canary_percent <= 99):
            raise InvalidRolloutTransitionError("INVALID_CANARY_PERCENT", f"Canary must be in [1, 99], got {canary_percent}")
        snap = self._store.get_edition(edition_id)
        if snap is None:
            raise InvalidRolloutTransitionError("UNKNOWN_EDITION", f"Unknown edition {edition_id}")
        if str(snap["status"]) not in {"DRAFT", "CANARY"}:
            raise InvalidRolloutTransitionError("ILLEGAL_TRANSITION", f"Cannot canary from {snap['status']}")
        ts = timestamp_utc or _utc_now_iso()
        try:
            row = self._store.transition_edition_tx(
                edition_id=edition_id,
                target_status="CANARY",
                canary_percent=canary_percent,
                expected_version=expected_version,
                actor=actor,
                reason=reason,
                timestamp_utc=ts,
            )
        except OptimisticLockError as exc:
            raise StaleVersionConflictError(exc.expected_version, exc.actual_version, exc.edition_id) from exc

        invalidated = self._broadcast_invalidation(str(row["config_hash"]))
        return RolloutMutationResult(
            edition=self._row_to_edition(row),
            previous_version=int(row["previous_version"]),
            invalidated_modules=invalidated,
            fallback_mode=self._store.fallback_mode,
            warning=self._store.warning,
        )

    def activate_edition(
        self,
        edition_id: str,
        expected_version: int,
        actor: str = "release-operator",
        reason: str = "full production activation",
        timestamp_utc: str | None = None,
    ) -> RolloutMutationResult:
        snap = self._store.get_edition(edition_id)
        if snap is None:
            raise InvalidRolloutTransitionError("UNKNOWN_EDITION", f"Unknown edition {edition_id}")
        if str(snap["status"]) not in {"DRAFT", "CANARY", "ROLLED_BACK", "SUPERSEDED"}:
            raise InvalidRolloutTransitionError("ILLEGAL_TRANSITION", f"Cannot activate from {snap['status']}")
        ts = timestamp_utc or _utc_now_iso()
        try:
            row = self._store.transition_edition_tx(
                edition_id=edition_id,
                target_status="ACTIVE",
                canary_percent=100,
                expected_version=expected_version,
                actor=actor,
                reason=reason,
                timestamp_utc=ts,
            )
        except OptimisticLockError as exc:
            raise StaleVersionConflictError(exc.expected_version, exc.actual_version, exc.edition_id) from exc

        invalidated = self._broadcast_invalidation(str(row["config_hash"]))
        return RolloutMutationResult(
            edition=self._row_to_edition(row),
            previous_version=int(row["previous_version"]),
            invalidated_modules=invalidated,
            fallback_mode=self._store.fallback_mode,
            warning=self._store.warning,
        )

    def rollback_to_edition(
        self,
        target_edition_id: str,
        expected_version: int,
        actor: str = "oncall-engineer",
        reason: str = "acid swell policy regression rollback",
        timestamp_utc: str | None = None,
    ) -> RolloutMutationResult:
        ledger = self._store.get_ledger_state()
        target = self._store.get_edition(target_edition_id)
        if target is None:
            raise InvalidRolloutTransitionError("UNKNOWN_EDITION", f"Unknown rollback target {target_edition_id}")
        ts = timestamp_utc or _utc_now_iso()
        current_active = str(ledger["active_edition_id"]) if ledger else ""
        try:
            if current_active and current_active != target_edition_id:
                mid = self._store.transition_edition_tx(
                    edition_id=current_active,
                    target_status="ROLLED_BACK",
                    canary_percent=0,
                    expected_version=expected_version,
                    actor=actor,
                    reason=reason,
                    timestamp_utc=ts,
                )
                next_expected = int(mid["version_seq"])
            else:
                next_expected = expected_version

            row = self._store.transition_edition_tx(
                edition_id=target_edition_id,
                target_status="ACTIVE",
                canary_percent=100,
                expected_version=next_expected,
                actor=actor,
                reason=f"rollback_restore: {reason}",
                timestamp_utc=ts,
            )
        except OptimisticLockError as exc:
            raise StaleVersionConflictError(exc.expected_version, exc.actual_version, exc.edition_id) from exc

        invalidated = self._broadcast_invalidation(str(row["config_hash"]))
        return RolloutMutationResult(
            edition=self._row_to_edition(row),
            previous_version=expected_version,
            invalidated_modules=invalidated,
            fallback_mode=self._store.fallback_mode,
            warning=self._store.warning,
        )
