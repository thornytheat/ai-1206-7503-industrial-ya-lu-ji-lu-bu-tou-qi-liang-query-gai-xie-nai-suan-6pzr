"""Unit tests for eval_rollout_governance: paired A/B scoring, withdrawal races, idempotency, strata."""

from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

from filter_cloth_query.eval_rollout_governance import (
    AnnotationGovernanceStore,
    CitationInvalidAtCommitError,
    EvalRolloutGovernanceService,
    ExclusionReason,
    InvalidAnnotationTransitionError,
    LabelLifecycle,
    ReportStatus,
    ReportVerdict,
)


def _entry(
    query_id: str,
    stratum_tag: str,
    baseline: list[str],
    candidate: list[str],
) -> dict[str, object]:
    return {
        "query_id": query_id,
        "query_text": query_id,
        "stratum_tag": stratum_tag,
        "baseline_predictions": baseline,
        "candidate_predictions": candidate,
    }


class TestEvalRolloutGovernance(unittest.TestCase):
    """Citation-governance semantics across the four stated business constraints."""

    def setUp(self) -> None:
        self.svc = EvalRolloutGovernanceService(db_path=":memory:", k=5)
        for query_id, stratum, grades in [
            ("Q1", "STRATUM_A", {"PP-1": 2.0, "PP-2": 1.0}),
            ("Q2", "STRATUM_A", {"PET-1": 1.0}),
            ("Q3", "STRATUM_B", {"PTFE-1": 1.0}),
            ("Q4", "STRATUM_B", {"PA-1": 1.0}),
        ]:
            self.svc.correct_annotation(
                query_id=query_id,
                relevant_grades=grades,
                stratum_tag=stratum,
                idempotency_key=f"seed-{query_id}",
            )

    def tearDown(self) -> None:
        self.svc.close()

    def _batch(self) -> list[dict[str, object]]:
        return [
            _entry("Q1", "STRATUM_A", ["PP-2", "X"], ["PP-1", "PP-2"]),
            _entry("Q2", "STRATUM_A", ["X"], ["PET-1"]),
            _entry("Q3", "STRATUM_B", ["PTFE-1"], ["PTFE-1"]),
            # Q4: candidate has no recall (empty predictions) and must still be scored as zero.
            _entry("Q4", "STRATUM_B", ["PA-1"], []),
        ]

    # ------------------------------------------------ constraint 1: paired scoring
    def test_same_batch_same_label_revision_and_no_recall_still_counts(self) -> None:
        report = self.svc.run_comparison(
            comparison_id="R1",
            baseline_edition_id="dict-old",
            candidate_edition_id="dict-new",
            batch=self._batch(),
        )
        self.assertEqual(report.status, ReportStatus.PUBLISHED)
        self.assertEqual(report.verdict, ReportVerdict.CITABLE)
        self.assertEqual(report.citable_query_count, 4)
        self.assertEqual(report.total_queries, 4)

        q4 = next(item for item in report.per_query if item.query_id == "Q4")
        self.assertTrue(q4.citable)
        self.assertEqual(q4.candidate["mean_recall"], 0.0)
        self.assertEqual(q4.candidate["zero_recall_rate"], 1.0)
        self.assertEqual(q4.baseline["zero_recall_rate"], 0.0)
        # Empty-prediction miss enters the denominator; Q1+Q2 gains still outweigh the Q4 loss.
        self.assertGreater(report.candidate_metrics["mean_recall"], report.baseline_metrics["mean_recall"])
        self.assertEqual(report.delta_metrics["mean_recall"], round(
            report.candidate_metrics["mean_recall"] - report.baseline_metrics["mean_recall"], 6))

        # Every query cites exactly one shared, current label revision.
        citations = self.svc._store.get_citations("R1")
        self.assertEqual({c["query_id"] for c in citations}, {"Q1", "Q2", "Q3", "Q4"})
        self.assertTrue(all(c["label_revision"] == 1 for c in citations))

    def test_paired_win_loss_tie_tally_reflects_per_query_recall(self) -> None:
        report = self.svc.run_comparison(
            "R-TALLY", "dict-old", "dict-new", self._batch(), persist=False
        )
        # Q1 improvement, Q2 improvement, Q3 tie, Q4 loss -> 2 wins / 1 loss / 1 tie.
        self.assertEqual((report.paired_wins, report.paired_losses, report.paired_ties), (2, 1, 1))
        self.assertIsNone(self.svc.get_report("R-TALLY"))

    # ------------------------------------------- constraint 2: withdrawal vs publication race
    def test_withdrawal_invalidates_published_reports_citing_it(self) -> None:
        report = self.svc.run_comparison("R2", "old", "new", self._batch())
        check_before = self.svc.check_citation("R2")
        self.assertTrue(check_before.citable)

        outcome = self.svc.withdraw_annotation("Q3", idempotency_key="wd-Q3-1")
        self.assertTrue(outcome.applied)
        self.assertIn("R2", outcome.invalidated_report_ids)
        self.assertEqual(outcome.record.lifecycle, LabelLifecycle.WITHDRAWN)

        stored = self.svc.get_report("R2")
        self.assertEqual(stored.status, ReportStatus.INVALIDATED)
        self.assertEqual(stored.verdict, ReportVerdict.UNCITABLE)
        self.assertIn("LABEL_WITHDRAWAL:Q3", stored.invalidated_reason)

        check_after = self.svc.check_citation("R2")
        self.assertFalse(check_after.citable)
        self.assertEqual(check_after.status, ReportStatus.INVALIDATED)
        self.assertIn("STRATUM_B", check_after.quarantined_strata)
        # STRATUM_A never cited Q3 and remains citable as a partial scope.
        self.assertEqual(check_after.currently_citable_strata, ("STRATUM_A",))

    def test_report_after_committed_withdrawal_is_rejected_not_partially_published(self) -> None:
        self.svc.withdraw_annotation("Q3", idempotency_key="wd-Q3-before")
        # Once a withdrawal is effective, any report whose batch still contains that query cannot
        # be used for the release: publication aborts instead of silently dropping the evidence.
        with self.assertRaises(CitationInvalidAtCommitError) as ctx:
            self.svc.run_comparison("R3", "old", "new", self._batch())
        stale = {item["query_id"]: item for item in ctx.exception.stale_citations}
        self.assertIn("Q3", stale)
        self.assertEqual(stale["Q3"]["observed_lifecycle"], LabelLifecycle.WITHDRAWN.value)
        self.assertIsNone(self.svc.get_report("R3"))

    def test_commit_time_race_guard_rejects_when_citation_changes_inside_txn(self) -> None:
        """Deterministic guard: a withdrawal landing after scoring but before the publish commit
        must abort the publication rather than persist a report citing a dead revision."""
        original = AnnotationGovernanceStore.publish_report_tx

        def racy_publish(store, *args, **kwargs):  # type: ignore[no-untyped-def]
            self.svc.withdraw_annotation("Q2", idempotency_key="wd-Q2-txn-race")
            return original(store, *args, **kwargs)

        AnnotationGovernanceStore.publish_report_tx = racy_publish  # type: ignore[assignment]
        try:
            with self.assertRaises(CitationInvalidAtCommitError) as ctx:
                self.svc.run_comparison("R3-RACE", "old", "new", self._batch())
            self.assertIn("Q2", {item["query_id"] for item in ctx.exception.stale_citations})
        finally:
            AnnotationGovernanceStore.publish_report_tx = original  # type: ignore[assignment]
        self.assertIsNone(self.svc.get_report("R3-RACE"))

    def test_concurrent_withdrawal_and_publication_has_no_interleaved_success(self) -> None:
        barrier = threading.Barrier(2)
        outcomes: list[object] = []

        def publish() -> None:
            barrier.wait()
            try:
                self.svc.run_comparison("R-RACE", "old", "new", self._batch())
                outcomes.append("PUBLISHED")
            except CitationInvalidAtCommitError:
                outcomes.append("REJECTED")

        def withdraw() -> None:
            barrier.wait()
            self.svc.withdraw_annotation("Q2", idempotency_key="wd-Q2-race")
            outcomes.append("WITHDRAWN")

        threads = [threading.Thread(target=publish), threading.Thread(target=withdraw)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertIn("WITHDRAWN", outcomes)
        report = self.svc.get_report("R-RACE")
        if report is None:
            self.assertEqual(outcomes.count("REJECTED"), 1)
            return
        # If publication won the commit race, the withdrawal invalidated it immediately;
        # either way no report can remain citable while carrying the withdrawn annotation.
        self.assertFalse(self.svc.check_citation("R-RACE").citable)
        self.assertEqual(report.status, ReportStatus.INVALIDATED)
        self.assertIn("LABEL_WITHDRAWAL:Q2", report.invalidated_reason)

    def test_correction_invalidates_prior_report_and_new_report_picks_new_revision(self) -> None:
        self.svc.run_comparison("R4", "old", "new", self._batch())
        correction = self.svc.correct_annotation(
            "Q1",
            relevant_grades={"PP-1": 2.0},
            stratum_tag="STRATUM_A",
            idempotency_key="fix-Q1-r2",
        )
        self.assertEqual(correction.record.revision, 2)
        self.assertIn("R4", correction.invalidated_report_ids)
        self.assertEqual(self.svc.get_report("R4").status, ReportStatus.INVALIDATED)

        rebuilt = self.svc.run_comparison("R5", "old", "new", self._batch())
        q1_citation = next(c for c in self.svc._store.get_citations("R5") if c["query_id"] == "Q1")
        self.assertEqual(q1_citation["label_revision"], 2)
        self.assertTrue(self.svc.check_citation("R5").citable)

    # ---------------------------------------------- constraint 3: idempotent retries
    def test_same_correction_retried_applies_exactly_once(self) -> None:
        first = self.svc.correct_annotation(
            "Q1", {"PP-1": 3.0}, "STRATUM_A", idempotency_key="fix-Q1-once"
        )
        second = self.svc.correct_annotation(
            "Q1", {"PP-1": 9.0}, "STRATUM_A", idempotency_key="fix-Q1-once"
        )
        self.assertTrue(first.applied and not first.replayed)
        self.assertFalse(second.applied)
        self.assertTrue(second.replayed)
        self.assertEqual(first.record.revision, second.record.revision)
        self.assertEqual(second.record.relevant_grades, {"PP-1": 3.0})
        self.assertEqual(self.svc.get_annotation("Q1").revision, 2)

    def test_withdrawal_retry_is_idempotent_and_double_withdraw_rejected(self) -> None:
        w1 = self.svc.withdraw_annotation("Q4", idempotency_key="wd-Q4-once")
        w2 = self.svc.withdraw_annotation("Q4", idempotency_key="wd-Q4-once")
        self.assertTrue(w1.applied)
        self.assertTrue(w2.replayed)
        with self.assertRaises(InvalidAnnotationTransitionError) as ctx:
            self.svc.withdraw_annotation("Q4", idempotency_key="wd-Q4-again")
        self.assertEqual(ctx.exception.code, "ALREADY_WITHDRAWN")
        with self.assertRaises(InvalidAnnotationTransitionError) as ctx:
            self.svc.correct_annotation("Q4", {"PA-1": 1.0}, "STRATUM_B", idempotency_key="fix-dead")
        self.assertEqual(ctx.exception.code, "ANNOTATION_WITHDRAWN")

    # ----------------------------------------- constraint 4: partial report / hard cases
    def test_unlabeled_hard_case_quarantines_only_its_stratum(self) -> None:
        batch = self._batch() + [_entry("Q9", "STRATUM_C", ["PP-1"], ["PET-1"])]
        report = self.svc.run_comparison("R6", "old", "new", batch)
        self.assertEqual(report.verdict, ReportVerdict.CITABLE)
        self.assertEqual(report.quarantined_query_count, 1)
        self.assertEqual(report.citable_strata, ("STRATUM_A", "STRATUM_B"))
        self.assertEqual(report.quarantined_strata, ("STRATUM_C",))

        stratum_c = next(s for s in report.stratum_verdicts if s.stratum_tag == "STRATUM_C")
        self.assertEqual(stratum_c.verdict, ReportVerdict.UNCITABLE)
        self.assertEqual(stratum_c.exclusion_reasons, {ExclusionReason.LABEL_MISSING.value: 1})
        # Quarantined stratum contributes nothing to the rollout-facing aggregate.
        self.assertEqual(report.citable_query_count, 4)

        # The unlabeled query is visible but never cited.
        q9 = next(q for q in report.per_query if q.query_id == "Q9")
        self.assertFalse(q9.citable)
        self.assertEqual(q9.exclusion_reasons, (ExclusionReason.LABEL_MISSING.value,))
        self.assertNotIn("Q9", {c["query_id"] for c in self.svc._store.get_citations("R6")})

    def test_withdrawn_query_blocks_publication_even_if_its_stratum_has_healthy_peers(self) -> None:
        self.svc.withdraw_annotation("Q3", idempotency_key="wd-Q3-stratum")
        # STRATUM_B still has a healthy Q4, but a withdrawn annotation anywhere in the batch
        # vetoes publication: callers must rebuild a batch that drops the affected work condition
        # rather than silently averaging around the dead label.
        with self.assertRaises(CitationInvalidAtCommitError):
            self.svc.run_comparison("R7", "old", "new", self._batch())
        self.assertIsNone(self.svc.get_report("R7"))

        # Dropping the affected stratum yields a clean, citable report over the remaining evidence.
        remaining = [row for row in self._batch() if row["stratum_tag"] != "STRATUM_B"]
        rebuilt = self.svc.run_comparison("R7-REBUILT", "old", "new", remaining)
        self.assertEqual(rebuilt.citable_strata, ("STRATUM_A",))
        self.assertEqual(rebuilt.verdict, ReportVerdict.CITABLE)

    def test_empty_relevant_and_all_negative_buckets_are_uncitable_but_isolated(self) -> None:
        self.svc.correct_annotation("Q5", {}, "STRATUM_D", idempotency_key="seed-Q5")
        self.svc.correct_annotation("Q6", {"X": 0.0}, "STRATUM_D", idempotency_key="seed-Q6")
        report = self.svc.run_comparison(
            "R8",
            "old",
            "new",
            [_entry("Q5", "STRATUM_D", ["X"], ["X"]), _entry("Q6", "STRATUM_D", ["X"], ["X"])],
        )
        reasons = {
            reason
            for s in report.stratum_verdicts
            for reason in s.exclusion_reasons
        }
        self.assertIn(ExclusionReason.EMPTY_RELEVANT_SET.value, reasons)
        self.assertIn(ExclusionReason.ALL_NEGATIVE_BUCKET.value, reasons)
        self.assertEqual(report.citable_query_count, 0)
        self.assertEqual(report.verdict, ReportVerdict.UNCITABLE)

    # ------------------------------------------------------------- persistence
    def test_wal_store_persists_across_reopen_and_supports_memory_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "governance.sqlite"
            svc1 = EvalRolloutGovernanceService(db_path=db_path)
            svc1.correct_annotation("Q1", {"PP-1": 1.0}, "A", idempotency_key="k1")
            svc1.run_comparison("RP", "old", "new", [_entry("Q1", "A", ["PP-1"], ["PP-1"])])
            svc1.withdraw_annotation("Q1", idempotency_key="wd1")
            svc1.close()

            svc2 = EvalRolloutGovernanceService(db_path=db_path)
            try:
                self.assertEqual(svc2.get_annotation("Q1").lifecycle, LabelLifecycle.WITHDRAWN)
                self.assertEqual(svc2.get_report("RP").status, ReportStatus.INVALIDATED)
                # Replaying the same key after reopen still cannot create another revision.
                replay = svc2.correct_annotation("Q1", {"PP-1": 2.0}, "A", idempotency_key="k1")
                self.assertTrue(replay.replayed)
            finally:
                svc2.close()

        with tempfile.TemporaryDirectory() as tmp_dir:
            blocker = Path(tmp_dir) / "regular_file_blocker"
            blocker.write_text("x", encoding="utf-8")
            fallback = AnnotationGovernanceStore(blocker / "nested.sqlite")
            try:
                self.assertEqual(fallback.fallback_mode, "MEMORY_FALLBACK")
                self.assertIn("DB_PATH_UNWRITABLE_FALLBACK", fallback.warning)
            finally:
                fallback.close()

    def test_duplicate_report_id_and_empty_batch_rejected(self) -> None:
        batch = self._batch()
        self.svc.run_comparison("RDUP", "old", "new", batch)
        with self.assertRaises(InvalidAnnotationTransitionError) as ctx:
            self.svc.run_comparison("RDUP", "old", "new", batch)
        self.assertEqual(ctx.exception.code, "DUPLICATE_REPORT_ID")
        with self.assertRaises(ValueError):
            self.svc.run_comparison("REMPTY", "old", "new", [])


if __name__ == "__main__":
    unittest.main()
