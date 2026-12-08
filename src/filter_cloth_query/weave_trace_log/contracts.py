"""Data contracts for SHA-256 hash-chained audit receipts and atomic exports."""

from __future__ import annotations

from dataclasses import dataclass


class TraceExportError(OSError):
    """Raised when atomic trace export cannot write to the target filesystem path."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


@dataclass(frozen=True)
class TraceReceipt:
    """Single immutable audit receipt linked to the preceding entry hash."""

    seq_no: int
    trace_id: str
    timestamp_utc: str
    config_hash: str
    query_digest: str
    rewrite_summary: tuple[str, ...]
    blocked_polymers: tuple[str, ...]
    ood_rejected: bool
    prev_hash: str
    entry_hash: str

    def to_dict(self) -> dict[str, object]:
        return {
            "seq_no": self.seq_no,
            "trace_id": self.trace_id,
            "timestamp_utc": self.timestamp_utc,
            "config_hash": self.config_hash,
            "query_digest": self.query_digest,
            "rewrite_summary": list(self.rewrite_summary),
            "blocked_polymers": list(self.blocked_polymers),
            "ood_rejected": self.ood_rejected,
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
        }


@dataclass(frozen=True)
class ChainVerificationReport:
    """Integrity audit report verifying sequential SHA-256 chain continuity."""

    total_entries: int
    valid: bool
    broken_seq_nos: tuple[int, ...]
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "total_entries": self.total_entries,
            "valid": self.valid,
            "broken_seq_nos": list(self.broken_seq_nos),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ExportReceipt:
    """Confirmation metadata produced by atomic fsync + os.replace JSON export."""

    output_path: str
    entry_count: int
    file_sha256: str
    atomic_replaced: bool
    fallback_used: bool = False
    warning: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "output_path": self.output_path,
            "entry_count": self.entry_count,
            "file_sha256": self.file_sha256,
            "atomic_replaced": self.atomic_replaced,
            "fallback_used": self.fallback_used,
            "warning": self.warning,
        }
