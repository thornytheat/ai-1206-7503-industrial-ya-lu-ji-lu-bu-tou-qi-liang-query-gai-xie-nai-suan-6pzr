"""Unit tests for cloth_offline_eval MRR, NDCG@k, Recall@k, and empty/all-negative bucket isolation."""

from __future__ import annotations

import unittest

from filter_cloth_query.cloth_offline_eval import (
    ClothOfflineEvalService,
    EvalBucketStatus,
    EvalSample,
)


class TestClothOfflineEval(unittest.TestCase):
    """Ranking metric accuracy and degenerate-bucket zero-division tests."""

    def test_standard_ranking_metrics_exact_values(self) -> None:
        svc = ClothOfflineEvalService()
        sample = EvalSample(
            query_id="Q1",
            query_text="750B丙纶斜纹",
            predictions=("PET-621", "PP-750B", "PP-750A"),
            relevant_grades={"PP-750B": 2.0, "PP-750A": 1.0},
        )
        res = svc.evaluate_sample(sample, k=3)
        self.assertEqual(res.status_code, EvalBucketStatus.OK)
        self.assertAlmostEqual(res.mrr, 0.5, places=6)
        self.assertAlmostEqual(res.recall_at_k, 1.0, places=6)
        self.assertGreater(res.ndcg_at_k, 0.5)
        self.assertLess(res.ndcg_at_k, 1.0)

    def test_empty_relevant_set_returns_safe_zero_without_crash(self) -> None:
        svc = ClothOfflineEvalService()
        sample = EvalSample(
            query_id="Q_EMPTY_REL",
            query_text="未知滤布",
            predictions=("PP-750B",),
            relevant_grades={},
            bucket_tag="EMPTY_RELEVANT_SET",
        )
        res = svc.evaluate_sample(sample, k=5)
        self.assertEqual(res.status_code, EvalBucketStatus.EMPTY_RELEVANT_SET)
        self.assertEqual(res.mrr, 0.0)
        self.assertEqual(res.ndcg_at_k, 0.0)
        self.assertEqual(res.recall_at_k, 0.0)

    def test_empty_predictions_counted_as_zero_miss_in_scorable_pool(self) -> None:
        svc = ClothOfflineEvalService()
        s_ok = EvalSample("Q1", "750B", ("PP-750B",), {"PP-750B": 1.0})
        s_empty = EvalSample("Q2", "PTFE", (), {"PTFE-901": 1.0}, bucket_tag="EMPTY_PREDICTIONS")
        report = svc.evaluate_dataset([s_ok, s_empty], k=5)
        self.assertEqual(report.total_queries, 2)
        self.assertEqual(report.evaluated_queries, 2)
        self.assertEqual(report.empty_prediction_count, 1)
        self.assertAlmostEqual(report.mean_mrr, 0.5, places=6)
        self.assertAlmostEqual(report.mean_recall, 0.5, places=6)

    def test_all_negative_bucket_isolated_from_positive_denominator(self) -> None:
        svc = ClothOfflineEvalService()
        samples = [
            EvalSample("Q_POS", "750B", ("PP-750B",), {"PP-750B": 2.0}),
            EvalSample("Q_NEG_1", "PA强酸", ("PA-108",), {"PA-108": 0.0, "PET-621": 0.0}),
            EvalSample("Q_NEG_2", "PA浓酸", ("PA-108",), {"PA-108": 0.0}),
        ]
        report = svc.evaluate_dataset(samples, k=5)
        self.assertEqual(report.total_queries, 3)
        self.assertEqual(report.evaluated_queries, 1)
        self.assertEqual(report.all_negative_count, 2)
        self.assertAlmostEqual(report.mean_ndcg, 1.0, places=6)
        self.assertEqual(report.bucket_breakdown["ALL_NEGATIVE_BUCKET"], 2)

    def test_duplicate_predictions_do_not_inflate_recall_above_one(self) -> None:
        svc = ClothOfflineEvalService()
        sample = EvalSample(
            query_id="Q_DUP",
            query_text="PP",
            predictions=("PP-750B", "PP-750B", "PP-750B"),
            relevant_grades={"PP-750B": 1.0, "PP-750A": 1.0},
        )
        res = svc.evaluate_sample(sample, k=3)
        self.assertAlmostEqual(res.recall_at_k, 0.5, places=6)

    def test_non_positive_k_and_all_empty_dataset(self) -> None:
        svc = ClothOfflineEvalService()
        empty_report = svc.evaluate_dataset([], k=5)
        self.assertEqual(empty_report.total_queries, 0)
        self.assertEqual(empty_report.mean_mrr, 0.0)
        self.assertEqual(empty_report.pr_auc_proxy, 0.0)

        with self.assertRaises(ValueError):
            svc.evaluate_dataset([], k=0)


if __name__ == "__main__":
    unittest.main()
