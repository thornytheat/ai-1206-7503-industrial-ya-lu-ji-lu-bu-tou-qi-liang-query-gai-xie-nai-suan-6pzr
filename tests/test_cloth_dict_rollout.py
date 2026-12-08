"""Unit tests for cloth_dict_rollout SQLite WAL optimistic locking, rollback, and cache invalidation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from filter_cloth_query.acid_swell_guard import AcidSwellGuardService
from filter_cloth_query.cloth_dict_rollout import (
    ClothDictRolloutService,
    EditionStatus,
    InvalidRolloutTransitionError,
    StaleVersionConflictError,
)
from filter_cloth_query.weave_syn_graph import SynEdge, WeaveSynGraphService
from filter_cloth_query.weave_trace_log import WeaveTraceLogService


class TestClothDictRollout(unittest.TestCase):
    """Persistence, optimistic locking, and cross-module invalidation tests."""

    def test_publish_canary_activate_and_broadcast_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "rollout.sqlite"
            syn = WeaveSynGraphService(edges=[SynEdge("750B", "PP-TWILL", -0.15)], config_hash="init")
            guard = AcidSwellGuardService(config_hash="init")
            trace = WeaveTraceLogService(config_hash="init")
            rollout = ClothDictRolloutService(db_path=db_path, syn_graph=syn, swell_guard=guard, trace_log=trace)
            try:
                syn.plan_rewrites(["750B"])
                guard.evaluate_candidate("PP-750B", "PP", 2.0, 50.0, "2026-06-15T08:00:00Z")
                trace.get_cached_summary()
                self.assertEqual(syn.cache_size, 1)
                self.assertEqual(guard.cache_size, 1)
                self.assertEqual(trace.cache_size, 1)

                r1 = rollout.publish_draft("ed-2026-01", {"syn_edges": []}, expected_version=0)
                self.assertEqual(r1.edition.version_seq, 1)
                self.assertEqual(r1.edition.status, EditionStatus.DRAFT)

                r2 = rollout.promote_canary("ed-2026-01", canary_percent=25, expected_version=1)
                self.assertEqual(r2.edition.status, EditionStatus.CANARY)
                self.assertEqual(set(r2.invalidated_modules), {"weave_syn_graph", "acid_swell_guard", "weave_trace_log"})
                self.assertEqual(syn.cache_size, 0)
                self.assertEqual(guard.cache_size, 0)
                self.assertEqual(trace.cache_size, 0)

                r3 = rollout.activate_edition("ed-2026-01", expected_version=2)
                self.assertEqual(r3.edition.status, EditionStatus.ACTIVE)
                self.assertEqual(r3.edition.version_seq, 3)
            finally:
                rollout.close()

    def test_stale_version_submission_rejected_with_conflict_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            rollout = ClothDictRolloutService(db_path=Path(tmp_dir) / "lock.sqlite")
            try:
                rollout.publish_draft("ed-v1", {"k": 1}, expected_version=0)
                rollout.activate_edition("ed-v1", expected_version=1)
                with self.assertRaises(StaleVersionConflictError) as ctx:
                    rollout.publish_draft("ed-stale", {"k": 99}, expected_version=1)
                self.assertEqual(ctx.exception.expected_version, 1)
                self.assertEqual(ctx.exception.actual_version, 2)
            finally:
                rollout.close()

    def test_rollback_restores_previous_edition_and_invalidates_caches(self) -> None:
        syn = WeaveSynGraphService(edges=[SynEdge("750B", "PP-TWILL", -0.15)], config_hash="init")
        guard = AcidSwellGuardService(config_hash="init")
        trace = WeaveTraceLogService(config_hash="init")
        rollout = ClothDictRolloutService(db_path=":memory:", syn_graph=syn, swell_guard=guard, trace_log=trace)
        try:
            e1 = rollout.publish_draft("ed-1", {"ver": 1}, expected_version=0)
            a1 = rollout.activate_edition("ed-1", expected_version=e1.edition.version_seq)
            e2 = rollout.publish_draft("ed-2", {"ver": 2}, expected_version=a1.edition.version_seq)
            a2 = rollout.activate_edition("ed-2", expected_version=e2.edition.version_seq)

            syn.plan_rewrites(["750B"])
            self.assertEqual(syn.cache_size, 1)

            rb = rollout.rollback_to_edition("ed-1", expected_version=a2.edition.version_seq)
            self.assertEqual(rb.edition.edition_id, "ed-1")
            self.assertEqual(rb.edition.status, EditionStatus.ACTIVE)
            self.assertEqual(syn.cache_size, 0)
            self.assertEqual(syn.config_hash, a1.edition.config_hash)
            self.assertEqual(guard.config_hash, a1.edition.config_hash)
            self.assertEqual(trace.config_hash, a1.edition.config_hash)
        finally:
            rollout.close()

    def test_unwritable_db_path_blocker_falls_back_to_memory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            blocker = Path(tmp_dir) / "blocker_file"
            blocker.write_text("regular file blocks subdir creation", encoding="utf-8")
            rollout = ClothDictRolloutService(db_path=blocker / "nested.sqlite")
            try:
                self.assertEqual(rollout.fallback_mode, "MEMORY_FALLBACK")
                self.assertIn("DB_PATH_UNWRITABLE_FALLBACK", rollout.warning)
                res = rollout.publish_draft("ed-mem", {"ok": True}, expected_version=0)
                self.assertEqual(res.fallback_mode, "MEMORY_FALLBACK")
                self.assertEqual(res.edition.version_seq, 1)
            finally:
                rollout.close()

    def test_invalid_canary_percent_and_duplicate_edition_rejected(self) -> None:
        rollout = ClothDictRolloutService(db_path=":memory:")
        try:
            rollout.publish_draft("ed-dup", {"v": 1}, expected_version=0)
            with self.assertRaises(InvalidRolloutTransitionError) as c_dup:
                rollout.publish_draft("ed-dup", {"v": 2}, expected_version=1)
            self.assertEqual(c_dup.exception.code, "DUPLICATE_EDITION_ID")

            with self.assertRaises(InvalidRolloutTransitionError) as c_can:
                rollout.promote_canary("ed-dup", canary_percent=100, expected_version=1)
            self.assertEqual(c_can.exception.code, "INVALID_CANARY_PERCENT")
        finally:
            rollout.close()

    def test_wal_ledger_persists_across_store_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "persist.sqlite"
            r1 = ClothDictRolloutService(db_path=db_path)
            r1.publish_draft("ed-persist", {"edges": [1, 2]}, expected_version=0)
            r1.activate_edition("ed-persist", expected_version=1)
            r1.close()

            r2 = ClothDictRolloutService(db_path=db_path)
            try:
                status = r2.current_status()
                self.assertEqual(status["editions_count"], 1)
                self.assertEqual(status["ledger"]["active_edition_id"], "ed-persist")
                self.assertEqual(status["ledger"]["version_seq"], 2)
            finally:
                r2.close()


if __name__ == "__main__":
    unittest.main()
