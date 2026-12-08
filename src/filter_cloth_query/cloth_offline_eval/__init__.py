"""Offline retrieval evaluator (MRR, NDCG@k, Recall@k) with degenerate bucket guards."""

from .contracts import (
    EvalBucketStatus,
    EvalSample,
    OfflineEvalReport,
    SampleEvalResult,
)
from .service import ClothOfflineEvalService

__all__ = [
    "ClothOfflineEvalService",
    "EvalBucketStatus",
    "EvalSample",
    "OfflineEvalReport",
    "SampleEvalResult",
]
