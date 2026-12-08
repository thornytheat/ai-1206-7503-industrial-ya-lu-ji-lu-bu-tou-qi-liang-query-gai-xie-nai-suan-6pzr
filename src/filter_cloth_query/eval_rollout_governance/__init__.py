"""Citation governance for offline dictionary A/B evaluation under annotation lifecycle changes."""

from .contracts import (
    AnnotationMutationResult,
    AnnotationRecord,
    CitationCheckResult,
    CitationInvalidAtCommitError,
    ComparisonReport,
    ExclusionReason,
    InvalidAnnotationTransitionError,
    LabelLifecycle,
    QueryComparison,
    ReportStatus,
    ReportVerdict,
    StaleLabelConflictError,
    StratumExclusion,
    StratumVerdict,
)
from .service import EvalRolloutGovernanceService
from .store import AnnotationGovernanceStore

__all__ = [
    "AnnotationGovernanceStore",
    "AnnotationMutationResult",
    "AnnotationRecord",
    "CitationCheckResult",
    "CitationInvalidAtCommitError",
    "ComparisonReport",
    "EvalRolloutGovernanceService",
    "ExclusionReason",
    "InvalidAnnotationTransitionError",
    "LabelLifecycle",
    "QueryComparison",
    "ReportStatus",
    "ReportVerdict",
    "StaleLabelConflictError",
    "StratumExclusion",
    "StratumVerdict",
]
