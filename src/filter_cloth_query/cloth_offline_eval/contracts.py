"""Data contracts for offline filter cloth ranking evaluation and empty-bucket semantics."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class EvalBucketStatus(str, Enum):
    """Explicit tri-state and normal classification for each evaluation sample."""

    OK = "OK"
    EMPTY_RELEVANT_SET = "EMPTY_RELEVANT_SET"
    EMPTY_PREDICTIONS = "EMPTY_PREDICTIONS"
    ALL_NEGATIVE_BUCKET = "ALL_NEGATIVE_BUCKET"


@dataclass(frozen=True)
class EvalSample:
    """Single labeled query evaluation record."""

    query_id: str
    query_text: str
    predictions: tuple[str, ...]
    relevant_grades: dict[str, float]
    bucket_tag: str = "STANDARD"


@dataclass(frozen=True)
class SampleEvalResult:
    """Per-query MRR, NDCG@k, Recall@k, and degenerate bucket status."""

    query_id: str
    mrr: float
    ndcg_at_k: float
    recall_at_k: float
    status_code: EvalBucketStatus
    bucket_tag: str

    def to_dict(self) -> dict[str, object]:
        return {
            "query_id": self.query_id,
            "mrr": round(self.mrr, 6),
            "ndcg_at_k": round(self.ndcg_at_k, 6),
            "recall_at_k": round(self.recall_at_k, 6),
            "status_code": self.status_code.value,
            "bucket_tag": self.bucket_tag,
        }


@dataclass(frozen=True)
class OfflineEvalReport:
    """Aggregated offline evaluation metrics isolating degenerate buckets from positive denominator."""

    k: int
    total_queries: int
    evaluated_queries: int
    empty_relevant_count: int
    empty_prediction_count: int
    all_negative_count: int
    mean_mrr: float
    mean_ndcg: float
    mean_recall: float
    pr_auc_proxy: float
    bucket_breakdown: dict[str, int] = field(default_factory=dict)
    per_query: tuple[SampleEvalResult, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "k": self.k,
            "total_queries": self.total_queries,
            "evaluated_queries": self.evaluated_queries,
            "empty_relevant_count": self.empty_relevant_count,
            "empty_prediction_count": self.empty_prediction_count,
            "all_negative_count": self.all_negative_count,
            "mean_mrr": round(self.mean_mrr, 6),
            "mean_ndcg": round(self.mean_ndcg, 6),
            "mean_recall": round(self.mean_recall, 6),
            "pr_auc_proxy": round(self.pr_auc_proxy, 6),
            "bucket_breakdown": dict(self.bucket_breakdown),
            "per_query": [item.to_dict() for item in self.per_query],
        }
