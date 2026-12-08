"""Unit tests for weave_trace_log SHA-256 hash chain, cache invalidation, and atomic JSON export."""

from __future__ import annotations

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

from filter_cloth_query.weave_trace_log import (
    TraceExportError,
    WeaveTraceLogService,
)


class TestWeaveTraceLog(unittest.TestCase):
    """Audit chain integrity, config_hash cache, and atomic export tests."""

    def test_sha256_hash_chain_links_and_verifies(self) -> None:
        svc = WeaveTraceLogService(config_hash="cfg-v1")
        r1 = svc.append_receipt("q1", ["750B -> PP-TWILL"], [], False, timestamp_utc="2026-06-15T08:00:00Z")
        r2 = svc.append_receipt("q2", ["108 -> PA-TWILL"], ["PA"], False, timestamp_utc="2026-06-15T08:01:00Z")
        self.assertEqual(r1.prev_hash, "0" * 64)
        self.assertEqual(r2.prev_hash, r1.entry_hash)
        report = svc.verify_chain()
        self.assertTrue(report.valid)
        self.assertEqual(report.total_entries, 2)
        self.assertEqual(report.broken_seq_nos, ())

    def test_tamper_detection_catches_modified_receipt(self) -> None:
        svc = WeaveTraceLogService(config_hash="cfg-v1")
        r1 = svc.append_receipt("q1", ["750B -> PP"], [], False, timestamp_utc="2026-06-15T08:00:00Z")
        r2 = svc.append_receipt("q2", ["621 -> PET"], ["PET"], False, timestamp_utc="2026-06-15T08:01:00Z")
        tampered = dataclasses.replace(r1, blocked_polymers=("TAMPERED",))
        report = svc.verify_chain([tampered, r2])
        self.assertFalse(report.valid)
        self.assertIn(1, report.broken_seq_nos)

    def test_config_hash_summary_cache_hit_and_invalidation(self) -> None:
        svc = WeaveTraceLogService(config_hash="cfg-a")
        svc.append_receipt("q1", ["750B -> PP"], [], False)
        sum1, hit1 = svc.get_cached_summary()
        sum2, hit2 = svc.get_cached_summary()
        self.assertFalse(hit1)
        self.assertTrue(hit2)
        self.assertEqual(sum1["entry_count"], 1)

        cleared = svc.invalidate_cache(new_config_hash="cfg-b")
        self.assertEqual(cleared, 1)
        self.assertEqual(svc.cache_size, 0)
        sum3, hit3 = svc.get_cached_summary()
        self.assertFalse(hit3)
        self.assertEqual(sum3["entry_count"], 0)
        self.assertEqual(sum3["config_hash"], "cfg-b")

    def test_atomic_json_export_replaces_existing_file_cleanly(self) -> None:
        svc = WeaveTraceLogService(config_hash="cfg-export")
        svc.append_receipt("q1", ["750B -> PP-TWILL"], ["PA"], False)
        with tempfile.TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / "trace_export.json"
            target.write_text('{"stale": true}', encoding="utf-8")
            receipt = svc.export_json_atomic(target)
            self.assertTrue(receipt.atomic_replaced)
            self.assertFalse(receipt.fallback_used)
            loaded = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(len(loaded["entries"]), 1)
            self.assertTrue(loaded["chain_verification"]["valid"])
            leftovers = [p for p in Path(tmp_dir).iterdir() if ".tmp." in p.name]
            self.assertEqual(leftovers, [])

    def test_unwritable_export_path_with_blocker_file_falls_back_or_raises(self) -> None:
        svc = WeaveTraceLogService(config_hash="cfg-fallback")
        svc.append_receipt("q1", ["750B"], [], False)
        with tempfile.TemporaryDirectory() as tmp_dir:
            blocker = Path(tmp_dir) / "blocker_file"
            blocker.write_text("regular file blocks directory", encoding="utf-8")
            bad_target = blocker / "nested_trace.json"
            fallback = Path(tmp_dir) / "fallback_trace.json"

            with self.assertRaises(TraceExportError) as err_ctx:
                svc.export_json_atomic(bad_target)
            self.assertEqual(err_ctx.exception.code, "ATOMIC_EXPORT_FAILED")

            fb_receipt = svc.export_json_atomic(bad_target, fallback_path=fallback)
            self.assertTrue(fb_receipt.fallback_used)
            self.assertTrue(fallback.is_file())

    def test_reordered_sequence_fails_chain_verification(self) -> None:
        svc = WeaveTraceLogService(config_hash="cfg-order")
        r1 = svc.append_receipt("q1", ["A"], [], False)
        r2 = svc.append_receipt("q2", ["B"], [], False)
        report = svc.verify_chain([r2, r1])
        self.assertFalse(report.valid)
        self.assertGreater(len(report.broken_seq_nos), 0)


if __name__ == "__main__":
    unittest.main()
