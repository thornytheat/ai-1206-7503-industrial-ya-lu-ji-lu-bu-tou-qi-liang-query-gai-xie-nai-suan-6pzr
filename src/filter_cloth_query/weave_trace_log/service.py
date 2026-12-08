"""Tamper-evident SHA-256 hash-chained trace logger with config_hash cache and atomic fsync export."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .contracts import (
    ChainVerificationReport,
    ExportReceipt,
    TraceExportError,
    TraceReceipt,
)

GENESIS_HASH = "0" * 64


def _compute_entry_hash(
    seq_no: int,
    trace_id: str,
    timestamp_utc: str,
    config_hash: str,
    query_digest: str,
    rewrite_summary: tuple[str, ...],
    blocked_polymers: tuple[str, ...],
    ood_rejected: bool,
    prev_hash: str,
) -> str:
    body = {
        "seq_no": seq_no,
        "trace_id": trace_id,
        "timestamp_utc": timestamp_utc,
        "config_hash": config_hash,
        "query_digest": query_digest,
        "rewrite_summary": list(rewrite_summary),
        "blocked_polymers": list(blocked_polymers),
        "ood_rejected": ood_rejected,
    }
    canonical = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(f"{canonical}|{prev_hash}".encode("utf-8")).hexdigest()


class WeaveTraceLogService:
    """Maintains an append-only hash-chained trace ledger and config_hash summary cache."""

    def __init__(self, config_hash: str = "init") -> None:
        self._config_hash = config_hash
        self._entries: list[TraceReceipt] = []
        self._summary_cache: dict[str, dict[str, object]] = {}

    @property
    def config_hash(self) -> str:
        return self._config_hash

    @property
    def cache_size(self) -> int:
        return len(self._summary_cache)

    @property
    def entries(self) -> tuple[TraceReceipt, ...]:
        return tuple(self._entries)

    def invalidate_cache(self, new_config_hash: str | None = None) -> int:
        cleared = len(self._summary_cache)
        self._summary_cache.clear()
        if new_config_hash is not None:
            self._config_hash = new_config_hash
        return cleared

    def append_receipt(
        self,
        query_digest: str,
        rewrite_summary: list[str] | tuple[str, ...],
        blocked_polymers: list[str] | tuple[str, ...],
        ood_rejected: bool,
        config_hash: str | None = None,
        trace_id: str | None = None,
        timestamp_utc: str | None = None,
    ) -> TraceReceipt:
        seq_no = len(self._entries) + 1
        prev_hash = self._entries[-1].entry_hash if self._entries else GENESIS_HASH
        eff_hash = config_hash or self._config_hash
        tid = trace_id or f"TR-{seq_no:06d}-{uuid.uuid4().hex[:8]}"
        ts = timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        rewrites = tuple(str(x) for x in rewrite_summary)
        blocked = tuple(str(x) for x in blocked_polymers)
        entry_hash = _compute_entry_hash(
            seq_no=seq_no,
            trace_id=tid,
            timestamp_utc=ts,
            config_hash=eff_hash,
            query_digest=query_digest,
            rewrite_summary=rewrites,
            blocked_polymers=blocked,
            ood_rejected=ood_rejected,
            prev_hash=prev_hash,
        )
        receipt = TraceReceipt(
            seq_no=seq_no,
            trace_id=tid,
            timestamp_utc=ts,
            config_hash=eff_hash,
            query_digest=query_digest,
            rewrite_summary=rewrites,
            blocked_polymers=blocked,
            ood_rejected=ood_rejected,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
        )
        self._entries.append(receipt)
        self._summary_cache.pop(eff_hash, None)
        return receipt

    def get_cached_summary(self, config_hash: str | None = None) -> tuple[dict[str, object], bool]:
        target_hash = config_hash or self._config_hash
        if target_hash in self._summary_cache:
            return dict(self._summary_cache[target_hash]), True
        matching = [e for e in self._entries if e.config_hash == target_hash]
        summary: dict[str, object] = {
            "config_hash": target_hash,
            "entry_count": len(matching),
            "ood_rejected_count": sum(1 for e in matching if e.ood_rejected),
            "blocked_events_count": sum(1 for e in matching if e.blocked_polymers),
            "tail_hash": matching[-1].entry_hash if matching else GENESIS_HASH,
        }
        self._summary_cache[target_hash] = summary
        return dict(summary), False

    def verify_chain(self, receipts: list[TraceReceipt] | tuple[TraceReceipt, ...] | None = None) -> ChainVerificationReport:
        items = list(self._entries if receipts is None else receipts)
        broken: list[int] = []
        expected_prev = GENESIS_HASH
        for idx, rec in enumerate(items, start=1):
            recomputed = _compute_entry_hash(
                seq_no=rec.seq_no,
                trace_id=rec.trace_id,
                timestamp_utc=rec.timestamp_utc,
                config_hash=rec.config_hash,
                query_digest=rec.query_digest,
                rewrite_summary=rec.rewrite_summary,
                blocked_polymers=rec.blocked_polymers,
                ood_rejected=rec.ood_rejected,
                prev_hash=expected_prev,
            )
            if rec.seq_no != idx or rec.prev_hash != expected_prev or rec.entry_hash != recomputed:
                broken.append(rec.seq_no)
            expected_prev = rec.entry_hash

        valid = len(broken) == 0
        reason = "SHA256_CHAIN_INTACT" if valid else f"CHAIN_TAMPER_DETECTED_AT:{broken}"
        return ChainVerificationReport(
            total_entries=len(items),
            valid=valid,
            broken_seq_nos=tuple(broken),
            reason=reason,
        )

    def export_json_atomic(
        self,
        output_path: str | Path,
        fallback_path: str | Path | None = None,
    ) -> ExportReceipt:
        payload = {
            "config_hash": self._config_hash,
            "chain_verification": self.verify_chain().to_dict(),
            "entries": [entry.to_dict() for entry in self._entries],
        }
        encoded = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        file_sha256 = hashlib.sha256(encoded).hexdigest()

        try:
            self._write_atomic_bytes(Path(output_path), encoded)
            return ExportReceipt(
                output_path=str(output_path),
                entry_count=len(self._entries),
                file_sha256=file_sha256,
                atomic_replaced=True,
                fallback_used=False,
            )
        except OSError as exc:
            if fallback_path is not None:
                self._write_atomic_bytes(Path(fallback_path), encoded)
                return ExportReceipt(
                    output_path=str(fallback_path),
                    entry_count=len(self._entries),
                    file_sha256=file_sha256,
                    atomic_replaced=True,
                    fallback_used=True,
                    warning=f"EXPORT_PATH_FALLBACK: {exc}",
                )
            raise TraceExportError("ATOMIC_EXPORT_FAILED", f"Cannot write trace export to {output_path}: {exc}") from exc

    @staticmethod
    def _write_atomic_bytes(target: Path, data: bytes) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.parent / f".{target.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        try:
            fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(str(tmp_path), str(target))
        except Exception:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise
