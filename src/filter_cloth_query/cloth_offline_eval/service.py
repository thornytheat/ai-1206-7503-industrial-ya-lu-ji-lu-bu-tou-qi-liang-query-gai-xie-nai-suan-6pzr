"""Offline evaluator computing MRR, NDCG@k, Recall@k, and PR-AUC proxy with zero-division guards."""

from __future__ import annotations

import math

from .contracts import (
    EvalBucketStatus,
    EvalSample,
    OfflineEvalReport,
    SampleEvalResult,
)


def _dcg_at_k(gains: list[float], k: int) -> float:
    total = 0.0
    for rank_idx, rel in enumerate(gains[:k], start=1):
        if rel > 0.0:
            total += (math.pow(2.0, rel) - 1.0) / math.log2(rank_idx + 1.0)
    return total


class ClothOfflineEvalService:
    """Evaluates ranking quality with safe EMPTY_RELEVANT_SET / EMPTY_PREDICTIONS / ALL_NEGATIVE_BUCKET handling."""

    def evaluate_sample(self, sample: EvalSample, k: int = 5) -> SampleEvalResult:
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")

        positive_items = {sku: rel for sku, rel in sample.relevant_grades.items() if rel > 0.0}
        if not sample.relevant_grades:
            return SampleEvalResult(
                query_id=sample.query_id,
                mrr=0.0,
                ndcg_at_k=0.0,
                recall_at_k=0.0,
                status_code=EvalBucketStatus.EMPTY_RELEVANT_SET,
                bucket_tag=sample.bucket_tag,
            )

        if not positive_items:
            return SampleEvalResult(
                query_id=sample.query_id,
                mrr=0.0,
                ndcg_at_k=0.0,
                recall_at_k=0.0,
                status_code=EvalBucketStatus.ALL_NEGATIVE_BUCKET,
                bucket_tag=sample.bucket_tag,
            )

        if not sample.predictions:
            return SampleEvalResult(
                query_id=sample.query_id,
                mrr=0.0,
                ndcg_at_k=0.0,
                recall_at_k=0.0,
                status_code=EvalBucketStatus.EMPTY_PREDICTIONS,
                bucket_tag=sample.bucket_tag,
            )

        dedup_preds: list[str] = list(dict.fromkeys(sample.predictions))
        top_k = dedup_preds[:k]

        mrr = 0.0
        for rank_idx, sku in enumerate(dedup_preds, start=1):
            if sku in positive_items:
                mrr = 1.0 / rank_idx
                break

        gains = [positive_items.get(sku, 0.0) for sku in top_k]
        ideal_gains = sorted(positive_items.values(), reverse=True)
        idcg = _dcg_at_k(ideal_gains, k)
        ndcg = (_dcg_at_k(gains, k) / idcg) if idcg > 0.0 else 0.0

        hits_in_k = sum(1 for sku in top_k if sku in positive_items)
        recall = hits_in_k / len(positive_items)

        return SampleEvalResult(
            query_id=sample.query_id,
            mrr=mrr,
            ndcg_at_k=ndcg,
            recall_at_k=recall,
            status_code=EvalBucketStatus.OK,
            bucket_tag=sample.bucket_tag,
        )

    @staticmethod
    def _compute_pr_auc_proxy(samples: list[EvalSample], k: int) -> float:
        ranked_pairs: list[tuple[float, int]] = []
        total_pos = 0
        for sample in samples:
            positives = {sku for sku, rel in sample.relevant_grades.items() if rel > 0.0}
            if not positives:
                continue
            total_pos += len(positives)
            for idx, sku in enumerate(dict.fromkeys(sample.predictions[:k])):
                score = 1.0 / (idx + 1.0)
                ranked_pairs.append((score, 1 if sku in positives else 0))

        if total_pos == 0 or not ranked_pairs:
            return 0.0

        ranked_pairs.sort(key=lambda pair: pair[0], reverse=True)
        tp = 0
        fp = 0
        prev_recall = 0.0
        ap = 0.0
        for _, is_pos in ranked_pairs:
            if is_pos:
                tp += 1
            else:
                fp += 1
            precision = tp / (tp + fp)
            recall = tp / total_pos
            ap += precision * (recall - prev_recall)
            prev_recall = recall
        return ap

    def evaluate_dataset(
        self,
        samples: list[EvalSample] | tuple[EvalSample, ...],
        k: int = 5,
    ) -> OfflineEvalReport:
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")

        per_query = [self.evaluate_sample(sample, k=k) for sample in samples]
        empty_rel_cnt = sum(1 for r in per_query if r.status_code == EvalBucketStatus.EMPTY_RELEVANT_SET)
        empty_pred_cnt = sum(1 for r in per_query if r.status_code == EvalBucketStatus.EMPTY_PREDICTIONS)
        all_neg_cnt = sum(1 for r in per_query if r.status_code == EvalBucketStatus.ALL_NEGATIVE_BUCKET)

        scorable = [
            r for r in per_query
            if r.status_code in {EvalBucketStatus.OK, EvalBucketStatus.EMPTY_PREDICTIONS}
        ]
        denom = len(scorable)
        mean_mrr = (sum(r.mrr for r in scorable) / denom) if denom > 0 else 0.0
        mean_ndcg = (sum(r.ndcg_at_k for r in scorable) / denom) if denom > 0 else 0.0
        mean_recall = (sum(r.recall_at_k for r in scorable) / denom) if denom > 0 else 0.0
        pr_auc = self._compute_pr_auc_proxy(list(samples), k=k)

        breakdown: dict[str, int] = {}
        for r in per_query:
            key = r.status_code.value
            breakdown[key] = breakdown.get(key, 0) + 1

        return OfflineEvalReport(
            k=k,
            total_queries=len(samples),
            evaluated_queries=denom,
            empty_relevant_count=empty_rel_cnt,
            empty_prediction_count=empty_pred_cnt,
            all_negative_count=all_neg_cnt,
            mean_mrr=mean_mrr,
            mean_ndcg=mean_ndcg,
            mean_recall=mean_recall,
            pr_auc_proxy=pr_auc,
            bucket_breakdown=breakdown,
            per_query=tuple(per_query),
        )
