"""Data contracts for offline-evaluation citation governance across dictionary editions.

This subsystem decides which parts of an old-vs-new dictionary comparison may still
be used as rollout evidence when annotations are corrected, withdrawn, or missing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class LabelLifecycle(str, Enum):
    """Lifecycle of a single annotation revision for one query."""

    ACTIVE = "ACTIVE"
    WITHDRAWN = "WITHDRAWN"
    MISSING = "MISSING"


class ReportVerdict(str, Enum):
    """Citation verdict for a whole comparison report or a single work-condition stratum."""

    CITABLE = "CITABLE"
    UNCITABLE = "UNCITABLE"


class ReportStatus(str, Enum):
    """Persistence status of a published comparison report."""

    PUBLISHED = "PUBLISHED"
    INVALIDATED = "INVALIDATED"


class ExclusionReason(str, Enum):
    """Why a query / stratum cannot be admitted as rollout evidence."""

    LABEL_WITHDRAWN = "LABEL_WITHDRAWN"
    LABEL_MISSING = "LABEL_MISSING"
    EMPTY_RELEVANT_SET = "EMPTY_RELEVANT_SET"
    ALL_NEGATIVE_BUCKET = "ALL_NEGATIVE_BUCKET"


class StaleLabelConflictError(RuntimeError):
    """Raised when a concurrent annotation commit invalidates an in-flight transaction."""

    def __init__(self, expected_revision: int, actual_revision: int, query_id: str) -> None:
        self.expected_revision = expected_revision
        self.actual_revision = actual_revision
        self.query_id = query_id
        super().__init__(
            f"[STALE_LABEL_CONFLICT] query={query_id} "
            f"expected_revision={expected_revision} actual_revision={actual_revision}"
        )


class InvalidAnnotationTransitionError(ValueError):
    """Raised when an annotation operation is illegal for the current lifecycle state."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


class CitationInvalidAtCommitError(RuntimeError):
    """Raised when report publication loses the citation race against a withdrawal/correction."""

    def __init__(self, stale_citations: list[dict[str, object]]) -> None:
        self.stale_citations = stale_citations
        super().__init__(f"[CITATION_INVALID_AT_COMMIT] {stale_citations}")


@dataclass(frozen=True)
class AnnotationRecord:
    """One immutable revision of a query's annotation (relevant grades + work-condition tag)."""

    query_id: str
    revision: int
    lifecycle: LabelLifecycle
    relevant_grades: dict[str, float]
    stratum_tag: str
    created_at_utc: str
    idempotency_key: str
    note: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "query_id": self.query_id,
            "revision": self.revision,
            "lifecycle": self.lifecycle.value,
            "relevant_grades": dict(self.relevant_grades),
            "stratum_tag": self.stratum_tag,
            "created_at_utc": self.created_at_utc,
            "idempotency_key": self.idempotency_key,
            "note": self.note,
        }


@dataclass(frozen=True)
class AnnotationMutationResult:
    """Outcome of an annotation correction or withdrawal (replays carry applied=False)."""

    record: AnnotationRecord
    operation: str
    applied: bool
    replayed: bool
    invalidated_report_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "record": self.record.to_dict(),
            "operation": self.operation,
            "applied": self.applied,
            "replayed": self.replayed,
            "invalidated_report_ids": list(self.invalidated_report_ids),
        }


@dataclass(frozen=True)
class QueryComparison:
    """Per-query paired scoring of baseline vs candidate dictionary on one shared annotation."""

    query_id: str
    stratum_tag: str
    label_revision: int
    label_lifecycle: LabelLifecycle
    citable: bool
    exclusion_reasons: tuple[str, ...]
    baseline: dict[str, float]
    candidate: dict[str, float]
    delta: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        return {
            "query_id": self.query_id,
            "stratum_tag": self.stratum_tag,
            "label_revision": self.label_revision,
            "label_lifecycle": self.label_lifecycle.value,
            "citable": self.citable,
            "exclusion_reasons": list(self.exclusion_reasons),
            "baseline": dict(self.baseline),
            "candidate": dict(self.candidate),
            "delta": dict(self.delta),
        }


@dataclass(frozen=True)
class StratumExclusion:
    """A citable-pool query that forces its whole work-condition stratum to be quarantined."""

    query_id: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {"query_id": self.query_id, "reasons": list(self.reasons)}


@dataclass(frozen=True)
class StratumVerdict:
    """Per work-condition (stratum) citation decision."""

    stratum_tag: str
    verdict: ReportVerdict
    total_queries: int
    citable_queries: int
    excluded_queries: int
    exclusion_reasons: dict[str, int]
    exclusions: tuple[StratumExclusion, ...]
    baseline_metrics: dict[str, float]
    candidate_metrics: dict[str, float]
    delta_metrics: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        return {
            "stratum_tag": self.stratum_tag,
            "verdict": self.verdict.value,
            "total_queries": self.total_queries,
            "citable_queries": self.citable_queries,
            "excluded_queries": self.excluded_queries,
            "exclusion_reasons": dict(self.exclusion_reasons),
            "exclusions": [item.to_dict() for item in self.exclusions],
            "baseline_metrics": dict(self.baseline_metrics),
            "candidate_metrics": dict(self.candidate_metrics),
            "delta_metrics": dict(self.delta_metrics),
        }


@dataclass(frozen=True)
class ComparisonReport:
    """Paired old-vs-new dictionary comparison with an explicit, system-decided citation scope."""

    report_id: str
    k: int
    baseline_edition_id: str
    candidate_edition_id: str
    annotation_digest: str
    verdict: ReportVerdict
    status: ReportStatus
    created_at_utc: str
    total_queries: int
    citable_query_count: int
    quarantined_query_count: int
    citable_strata: tuple[str, ...]
    quarantined_strata: tuple[str, ...]
    baseline_metrics: dict[str, float]
    candidate_metrics: dict[str, float]
    delta_metrics: dict[str, float]
    paired_wins: int
    paired_losses: int
    paired_ties: int
    stratum_verdicts: tuple[StratumVerdict, ...]
    per_query: tuple[QueryComparison, ...] = ()
    invalidated_reason: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "report_id": self.report_id,
            "k": self.k,
            "baseline_edition_id": self.baseline_edition_id,
            "candidate_edition_id": self.candidate_edition_id,
            "annotation_digest": self.annotation_digest,
            "verdict": self.verdict.value,
            "status": self.status.value,
            "created_at_utc": self.created_at_utc,
            "total_queries": self.total_queries,
            "citable_query_count": self.citable_query_count,
            "quarantined_query_count": self.quarantined_query_count,
            "citable_strata": list(self.citable_strata),
            "quarantined_strata": list(self.quarantined_strata),
            "baseline_metrics": dict(self.baseline_metrics),
            "candidate_metrics": dict(self.candidate_metrics),
            "delta_metrics": dict(self.delta_metrics),
            "paired_wins": self.paired_wins,
            "paired_losses": self.paired_losses,
            "paired_ties": self.paired_ties,
            "stratum_verdicts": [item.to_dict() for item in self.stratum_verdicts],
            "per_query": [item.to_dict() for item in self.per_query],
            "invalidated_reason": self.invalidated_reason,
        }


@dataclass(frozen=True)
class CitationCheckResult:
    """Result of re-checking whether a previously published report still supports rollout."""

    report_id: str
    citable: bool
    status: ReportStatus
    verdict: ReportVerdict
    invalidated_reason: str
    currently_citable_strata: tuple[str, ...]
    quarantined_strata: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "report_id": self.report_id,
            "citable": self.citable,
            "status": self.status.value,
            "verdict": self.verdict.value,
            "invalidated_reason": self.invalidated_reason,
            "currently_citable_strata": list(self.currently_citable_strata),
            "quarantined_strata": list(self.quarantined_strata),
        }
