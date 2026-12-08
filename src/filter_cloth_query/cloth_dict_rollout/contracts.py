"""Contracts for cloth dictionary edition lifecycle, optimistic locking, and rollout errors."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class EditionStatus(str, Enum):
    """Lifecycle states of a filter cloth lexicon & acid policy edition."""

    DRAFT = "DRAFT"
    CANARY = "CANARY"
    ACTIVE = "ACTIVE"
    SUPERSEDED = "SUPERSEDED"
    ROLLED_BACK = "ROLLED_BACK"


class StaleVersionConflictError(RuntimeError):
    """Raised when a mutation presents an outdated version_seq relative to SQLite ledger."""

    def __init__(self, expected_version: int, actual_version: int, edition_id: str) -> None:
        self.expected_version = expected_version
        self.actual_version = actual_version
        self.edition_id = edition_id
        super().__init__(
            f"[STALE_VERSION_CONFLICT] edition={edition_id} expected={expected_version} actual={actual_version}"
        )


class InvalidRolloutTransitionError(ValueError):
    """Raised when an invalid lifecycle transition or canary percentage is requested."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


@dataclass(frozen=True)
class DictionaryEdition:
    """Immutable snapshot metadata for a dictionary rollout edition."""

    edition_id: str
    version_seq: int
    status: EditionStatus
    canary_percent: int
    config_hash: str
    payload_digest: str
    created_at_utc: str
    author: str
    notes: str

    def to_dict(self) -> dict[str, object]:
        return {
            "edition_id": self.edition_id,
            "version_seq": self.version_seq,
            "status": self.status.value,
            "canary_percent": self.canary_percent,
            "config_hash": self.config_hash,
            "payload_digest": self.payload_digest,
            "created_at_utc": self.created_at_utc,
            "author": self.author,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class RolloutMutationResult:
    """Outcome of a dictionary publish, canary, activate, or rollback transition."""

    edition: DictionaryEdition
    previous_version: int
    invalidated_modules: tuple[str, ...]
    fallback_mode: str
    warning: str = ""
    metadata: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "edition": self.edition.to_dict(),
            "previous_version": self.previous_version,
            "invalidated_modules": list(self.invalidated_modules),
            "fallback_mode": self.fallback_mode,
            "warning": self.warning,
        }
