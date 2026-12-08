"""Citation-governance service: paired dictionary comparison with annotation lifecycle enforcement."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from filter_cloth_query.cloth_offline_eval import ClothOfflineEvalService, EvalSample

from .contracts import (
    AnnotationMutationResult,
    AnnotationRecord,
    CitationCheckResult,
    ComparisonReport,
    ExclusionReason,
    LabelLifecycle,
    QueryComparison,
    ReportStatus,
    ReportVerdict,
    StratumExclusion,
    StratumVerdict,
)
from .store import AnnotationGovernanceStore

METRIC_KEYS = ("mean_mrr", "mean_ndcg", "mean_recall", "pr_auc_proxy", "zero_recall_rate")
_DELTA_TOLERANCE = 1e-9


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical_digest(payload: object) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _round_metrics(metrics: dict[str, float]) -> dict[str, float]:
    return {key: round(float(metrics.get(key, 0.0)), 6) for key in METRIC_KEYS}


def _delta_metrics(candidate: dict[str, float], baseline: dict[str, float]) -> dict[str, float]:
    return _round_metrics({key: candidate.get(key, 0.0) - baseline.get(key, 0.0) for key in METRIC_KEYS})


class EvalRolloutGovernanceService:
    """Decides which strata/queries of an A/B dictionary comparison remain valid rollout evidence."""

    def __init__(self, db_path: str | Path = ":memory:", k: int = 5) -> None:
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        self._store = AnnotationGovernanceStore(db_path)
        self._evaluator = ClothOfflineEvalService()
        self._k = k

    @property
    def k(self) -> int:
        return self._k

    @property
    def fallback_mode(self) -> str:
        return self._store.fallback_mode

    @property
    def warning(self) -> str:
        return self._store.warning

    def close(self) -> None:
        self._store.close()

    # ------------------------------------------------------ annotation lifecycle
    def _load_record(self, query_id: str) -> AnnotationRecord | None:
        row = self._store.get_annotation(query_id)
        if row is None:
            return None
        return AnnotationRecord(
            query_id=str(row["query_id"]),
            revision=int(row["revision"]),
            lifecycle=LabelLifecycle(str(row["lifecycle"])),
            relevant_grades={str(sku): float(rel) for sku, rel in row["relevant_grades"].items()},
            stratum_tag=str(row["stratum_tag"]),
            created_at_utc=str(row["created_at_utc"]),
            idempotency_key=str(row["idempotency_key"]),
            note=str(row["note"]),
        )

    def correct_annotation(
        self,
        query_id: str,
        relevant_grades: dict[str, float],
        stratum_tag: str,
        idempotency_key: str,
        actor: str = "annotation-reviewer",
        note: str = "annotation correction",
        timestamp_utc: str | None = None,
    ) -> AnnotationMutationResult:
        """Apply an annotation correction exactly once per idempotency_key; retries replay."""
        if not idempotency_key or not idempotency_key.strip():
            raise ValueError("idempotency_key must be non-empty")
        if not query_id or not query_id.strip():
            raise ValueError("query_id must be non-empty")
        ts = timestamp_utc or _utc_now_iso()
        payload_digest = _canonical_digest(
            {"query_id": query_id, "relevant_grades": relevant_grades, "stratum_tag": stratum_tag}
        )
        outcome = self._store.upsert_annotation_tx(
            query_id=query_id,
            relevant_grades={str(sku): float(rel) for sku, rel in relevant_grades.items()},
            stratum_tag=str(stratum_tag),
            idempotency_key=idempotency_key,
            actor=actor,
            note=note,
            timestamp_utc=ts,
            payload_digest=payload_digest,
        )
        record = self._load_record(query_id)
        assert record is not None
        return AnnotationMutationResult(
            record=record,
            operation="CORRECT",
            applied=not bool(outcome["replayed"]),
            replayed=bool(outcome["replayed"]),
            invalidated_report_ids=tuple(outcome.get("invalidated_report_ids", ())),
        )

    def withdraw_annotation(
        self,
        query_id: str,
        idempotency_key: str,
        actor: str = "annotation-reviewer",
        note: str = "annotation withdrawn",
        timestamp_utc: str | None = None,
    ) -> AnnotationMutationResult:
        """Withdraw an annotation; every already-published report citing it is invalidated atomically."""
        if not idempotency_key or not idempotency_key.strip():
            raise ValueError("idempotency_key must be non-empty")
        ts = timestamp_utc or _utc_now_iso()
        payload_digest = _canonical_digest({"query_id": query_id, "operation": "WITHDRAW"})
        outcome = self._store.withdraw_annotation_tx(
            query_id=query_id,
            idempotency_key=idempotency_key,
            actor=actor,
            note=note,
            timestamp_utc=ts,
            payload_digest=payload_digest,
        )
        record = self._load_record(query_id)
        assert record is not None
        return AnnotationMutationResult(
            record=record,
            operation="WITHDRAW",
            applied=not bool(outcome["replayed"]),
            replayed=bool(outcome["replayed"]),
            invalidated_report_ids=tuple(outcome.get("invalidated_report_ids", ())),
        )

    def get_annotation(self, query_id: str) -> AnnotationRecord | None:
        return self._load_record(query_id)

    def list_annotations(self) -> tuple[AnnotationRecord, ...]:
        return tuple(self._to_record(row) for row in self._store.list_annotations())

    @staticmethod
    def _to_record(row: dict[str, object]) -> AnnotationRecord:
        return AnnotationRecord(
            query_id=str(row["query_id"]),
            revision=int(row["revision"]),  # type: ignore[arg-type]
            lifecycle=LabelLifecycle(str(row["lifecycle"])),
            relevant_grades={str(sku): float(rel) for sku, rel in row["relevant_grades"].items()},  # type: ignore[union-attr]
            stratum_tag=str(row["stratum_tag"]),
            created_at_utc=str(row["created_at_utc"]),
            idempotency_key=str(row["idempotency_key"]),
            note=str(row["note"]),
        )

    # ------------------------------------------------------------- A/B comparison
    @staticmethod
    def _exclusion_reasons(row: dict[str, object], record: AnnotationRecord | None) -> tuple[str, ...]:
        reasons: list[str] = []
        if record is None:
            reasons.append(ExclusionReason.LABEL_MISSING.value)
            return tuple(reasons)
        if record.lifecycle is LabelLifecycle.WITHDRAWN:
            reasons.append(ExclusionReason.LABEL_WITHDRAWN.value)
        if not record.relevant_grades:
            reasons.append(ExclusionReason.EMPTY_RELEVANT_SET.value)
        elif not any(rel > 0.0 for rel in record.relevant_grades.values()):
            reasons.append(ExclusionReason.ALL_NEGATIVE_BUCKET.value)
        return tuple(reasons)

    def _score_predictions(
        self, query_id: str, query_text: str, predictions: tuple[str, ...], record: AnnotationRecord
    ) -> dict[str, float]:
        sample = EvalSample(
            query_id=query_id,
            query_text=query_text,
            predictions=predictions,
            relevant_grades=dict(record.relevant_grades),
            bucket_tag=record.stratum_tag,
        )
        result = self._evaluator.evaluate_sample(sample, k=self._k)
        zero_recall = 1.0 if not predictions else 0.0
        return {
            "mean_mrr": result.mrr,
            "mean_ndcg": result.ndcg_at_k,
            "mean_recall": result.recall_at_k,
            "pr_auc_proxy": 0.0,
            "zero_recall_rate": zero_recall,
        }

    @staticmethod
    def _aggregate(samples_scored: list[dict[str, float]], samples_for_auc: list[EvalSample],
                   evaluator: ClothOfflineEvalService, k: int) -> dict[str, float]:
        if not samples_scored:
            return {key: 0.0 for key in METRIC_KEYS}
        agg = {
            key: sum(item[key] for item in samples_scored) / len(samples_scored)
            for key in ("mean_mrr", "mean_ndcg", "mean_recall", "zero_recall_rate")
        }
        agg["pr_auc_proxy"] = ClothOfflineEvalService._compute_pr_auc_proxy(samples_for_auc, k)
        return agg

    def run_comparison(
        self,
        comparison_id: str,
        baseline_edition_id: str,
        candidate_edition_id: str,
        batch: list[dict[str, object]],
        persist: bool = True,
        timestamp_utc: str | None = None,
    ) -> ComparisonReport:
        if not comparison_id or not comparison_id.strip():
            raise ValueError("comparison_id must be non-empty")
        if not batch:
            raise ValueError("comparison batch must be non-empty")

        # Hold the write lock across read-score-publish so a withdrawal/correction cannot land
        # between the annotation snapshot used for scoring and the commit-time citation check.
        with self._store.transaction_lock:
            return self._run_comparison_locked(
                comparison_id=comparison_id,
                baseline_edition_id=baseline_edition_id,
                candidate_edition_id=candidate_edition_id,
                batch=batch,
                persist=persist,
                timestamp_utc=timestamp_utc,
            )

    def _run_comparison_locked(
        self,
        comparison_id: str,
        baseline_edition_id: str,
        candidate_edition_id: str,
        batch: list[dict[str, object]],
        persist: bool,
        timestamp_utc: str | None,
    ) -> ComparisonReport:
        """Score both dictionaries on the same sample batch against one shared annotation revision."""
        ts = timestamp_utc or _utc_now_iso()
        per_query: list[QueryComparison] = []
        citable_scored_baseline: list[dict[str, float]] = []
        citable_scored_candidate: list[dict[str, float]] = []
        auc_samples_baseline: list[EvalSample] = []
        auc_samples_candidate: list[EvalSample] = []
        citations: list[dict[str, object]] = []
        # Scoring-time annotation snapshot for EVERY batch query, including non-citable ones,
        # so the publish transaction can detect a withdrawal landing after scoring.
        observed_snapshots: list[dict[str, object]] = []

        # stratum_tag -> working data
        strata_order: list[str] = []
        strata: dict[str, dict[str, object]] = {}

        for entry in batch:
            query_id = str(entry["query_id"])
            query_text = str(entry.get("query_text", query_id))
            baseline_preds = tuple(str(p) for p in entry.get("baseline_predictions", ()))
            candidate_preds = tuple(str(p) for p in entry.get("candidate_predictions", ()))
            record = self._load_record(query_id)
            observed_snapshots.append(
                {
                    "query_id": query_id,
                    "label_revision": record.revision if record is not None else 0,
                    # Missing labels use a distinct sentinel: they quarantine their stratum but
                    # must not be conflated with an explicit withdrawal.
                    "lifecycle": record.lifecycle.value if record is not None else LabelLifecycle.MISSING.value,
                }
            )
            stratum_tag = record.stratum_tag if record is not None else str(entry.get("stratum_tag", "UNKNOWN"))
            if stratum_tag not in strata:
                strata_order.append(stratum_tag)
                strata[stratum_tag] = {
                    "total": 0,
                    "citable_ids": [],
                    "exclusions": [],
                    "reason_counts": {},
                    "base_scored": [],
                    "cand_scored": [],
                    "auc_base": [],
                    "auc_cand": [],
                }
            bucket = strata[stratum_tag]
            bucket["total"] = int(bucket["total"]) + 1  # type: ignore[arg-type]

            reasons = self._exclusion_reasons(entry, record)  # type: ignore[arg-type]
            citable = record is not None and not reasons
            if citable:
                base_metrics = self._score_predictions(query_id, query_text, baseline_preds, record)
                cand_metrics = self._score_predictions(query_id, query_text, candidate_preds, record)
                eval_sample_base = EvalSample(query_id, query_text, baseline_preds, dict(record.relevant_grades), stratum_tag)
                eval_sample_cand = EvalSample(query_id, query_text, candidate_preds, dict(record.relevant_grades), stratum_tag)
                citations.append(
                    {"query_id": query_id, "label_revision": record.revision, "stratum_tag": stratum_tag}
                )
                citable_scored_baseline.append(base_metrics)
                citable_scored_candidate.append(cand_metrics)
                auc_samples_baseline.append(eval_sample_base)
                auc_samples_candidate.append(eval_sample_cand)
                bucket["citable_ids"].append(query_id)  # type: ignore[union-attr]
                bucket["base_scored"].append(base_metrics)  # type: ignore[union-attr]
                bucket["cand_scored"].append(cand_metrics)  # type: ignore[union-attr]
                bucket["auc_base"].append(eval_sample_base)  # type: ignore[union-attr]
                bucket["auc_cand"].append(eval_sample_cand)  # type: ignore[union-attr]
                label_revision = record.revision
                label_lifecycle = record.lifecycle
            else:
                base_metrics = {key: 0.0 for key in METRIC_KEYS}
                cand_metrics = {key: 0.0 for key in METRIC_KEYS}
                label_revision = record.revision if record is not None else 0
                label_lifecycle = record.lifecycle if record is not None else LabelLifecycle.MISSING
                exclusion = StratumExclusion(query_id=query_id, reasons=reasons)
                bucket["exclusions"].append(exclusion)  # type: ignore[union-attr]
                reason_counts = bucket["reason_counts"]  # type: ignore[assignment]
                for reason in reasons:
                    reason_counts[reason] = int(reason_counts.get(reason, 0)) + 1  # type: ignore[union-attr]

            per_query.append(
                QueryComparison(
                    query_id=query_id,
                    stratum_tag=stratum_tag,
                    label_revision=label_revision,
                    label_lifecycle=label_lifecycle,
                    citable=citable,
                    exclusion_reasons=reasons,
                    baseline=_round_metrics(base_metrics),
                    candidate=_round_metrics(cand_metrics),
                    delta=_delta_metrics(cand_metrics, base_metrics),
                )
            )

        # Per-stratum verdicts: quarantine the whole work condition if any query is not citable.
        stratum_verdicts: list[StratumVerdict] = []
        citable_strata: list[str] = []
        quarantined_strata: list[str] = []
        wins = losses = ties = 0
        for tag in strata_order:
            bucket = strata[tag]
            exclusions = tuple(bucket["exclusions"])  # type: ignore[arg-type]
            base_agg = self._aggregate(
                bucket["base_scored"], bucket["auc_base"], self._evaluator, self._k  # type: ignore[arg-type]
            )
            cand_agg = self._aggregate(
                bucket["cand_scored"], bucket["auc_cand"], self._evaluator, self._k  # type: ignore[arg-type]
            )
            verdict = ReportVerdict.CITABLE if not exclusions else ReportVerdict.UNCITABLE
            if verdict is ReportVerdict.CITABLE:
                citable_strata.append(tag)
                for base, cand in zip(bucket["base_scored"], bucket["cand_scored"]):  # type: ignore[arg-type]
                    wins, losses, ties = self._tally_pair(
                        cand["mean_recall"] - base["mean_recall"], wins, losses, ties
                    )
            else:
                quarantined_strata.append(tag)
            stratum_verdicts.append(
                StratumVerdict(
                    stratum_tag=tag,
                    verdict=verdict,
                    total_queries=int(bucket["total"]),  # type: ignore[arg-type]
                    citable_queries=len(bucket["citable_ids"]),  # type: ignore[arg-type]
                    excluded_queries=len(exclusions),
                    exclusion_reasons=dict(bucket["reason_counts"]),  # type: ignore[arg-type]
                    exclusions=exclusions,
                    baseline_metrics=_round_metrics(base_agg),
                    candidate_metrics=_round_metrics(cand_agg),
                    delta_metrics=_delta_metrics(cand_agg, base_agg),
                )
            )

        baseline_metrics = self._aggregate(citable_scored_baseline, auc_samples_baseline, self._evaluator, self._k)
        candidate_metrics = self._aggregate(citable_scored_candidate, auc_samples_candidate, self._evaluator, self._k)

        annotation_digest = self._annotation_digest(citations)
        report = ComparisonReport(
            report_id=comparison_id,
            k=self._k,
            baseline_edition_id=baseline_edition_id,
            candidate_edition_id=candidate_edition_id,
            annotation_digest=annotation_digest,
            verdict=ReportVerdict.CITABLE if citable_strata else ReportVerdict.UNCITABLE,
            status=ReportStatus.PUBLISHED,
            created_at_utc=ts,
            total_queries=len(batch),
            citable_query_count=len(citations),
            quarantined_query_count=len(batch) - len(citations),
            citable_strata=tuple(citable_strata),
            quarantined_strata=tuple(quarantined_strata),
            baseline_metrics=_round_metrics(baseline_metrics),
            candidate_metrics=_round_metrics(candidate_metrics),
            delta_metrics=_delta_metrics(candidate_metrics, baseline_metrics),
            paired_wins=wins,
            paired_losses=losses,
            paired_ties=ties,
            stratum_verdicts=tuple(stratum_verdicts),
            per_query=tuple(per_query),
        )

        if persist:
            self._store.publish_report_tx(
                report_id=comparison_id,
                k=self._k,
                baseline_edition_id=baseline_edition_id,
                candidate_edition_id=candidate_edition_id,
                annotation_digest=annotation_digest,
                report_json=json.dumps(report.to_dict(), ensure_ascii=False, sort_keys=True),
                citations=citations,
                observed_snapshots=observed_snapshots,
                timestamp_utc=ts,
            )
        return report

    @staticmethod
    def _tally_pair(recall_delta: float, wins: int, losses: int, ties: int) -> tuple[int, int, int]:
        if recall_delta > _DELTA_TOLERANCE:
            return wins + 1, losses, ties
        if recall_delta < -_DELTA_TOLERANCE:
            return wins, losses + 1, ties
        return wins, losses, ties + 1

    def _annotation_digest(self, citations: list[dict[str, object]]) -> str:
        active = [
            {
                "query_id": rec.query_id,
                "revision": rec.revision,
                "relevant_grades": rec.relevant_grades,
                "stratum_tag": rec.stratum_tag,
            }
            for rec in self.list_annotations()
            if rec.lifecycle is LabelLifecycle.ACTIVE
        ]
        return _canonical_digest({"citations": citations, "active_annotations": active})

    # ------------------------------------------------------------- report inspection
    def get_report(self, report_id: str) -> ComparisonReport | None:
        row = self._store.get_report_row(report_id)
        if row is None:
            return None
        payload = json.loads(str(row["report_json"]))
        if str(row["status"]) == ReportStatus.INVALIDATED.value:
            payload["status"] = ReportStatus.INVALIDATED.value
            payload["verdict"] = ReportVerdict.UNCITABLE.value
            payload["invalidated_reason"] = str(row["invalidated_reason"])
        return self._report_from_dict(payload)

    def list_reports(self) -> tuple[dict[str, object], ...]:
        return tuple(self._store.list_reports())

    def check_citation(self, report_id: str) -> CitationCheckResult:
        """Re-verify at decision time whether a published report can still back a rollout."""
        with self._store._tx_lock:
            row = self._store.get_report_row(report_id)
            if row is None:
                raise KeyError(f"Unknown report_id: {report_id}")
            citations = self._store.get_citations(report_id)
            currently_citable: list[str] = []
            quarantined: set[str] = set()
            for cite in citations:
                record = self._load_record(str(cite["query_id"]))
                if (
                    record is not None
                    and record.lifecycle is LabelLifecycle.ACTIVE
                    and record.revision == int(cite["label_revision"])
                    and record.relevant_grades
                    and any(rel > 0.0 for rel in record.relevant_grades.values())
                ):
                    currently_citable.append(str(cite["stratum_tag"]))
                else:
                    quarantined.add(str(cite["stratum_tag"]))
            citable_strata = sorted(set(currently_citable) - quarantined)
            invalidated = str(row["status"]) == ReportStatus.INVALIDATED.value
            # The persisted report status is the authoritative transaction outcome: a report
            # invalidated by a withdrawal/correction can never regain citability, even if the
            # live per-stratum scan happens to look healthy under a newer annotation revision.
            citable = (not invalidated) and bool(citable_strata) and not quarantined
            return CitationCheckResult(
                report_id=report_id,
                citable=citable,
                status=ReportStatus(str(row["status"])),
                verdict=ReportVerdict.CITABLE if citable else ReportVerdict.UNCITABLE,
                invalidated_reason=str(row["invalidated_reason"]),
                currently_citable_strata=tuple(citable_strata),
                quarantined_strata=tuple(sorted(quarantined)),
            )

    @staticmethod
    def _report_from_dict(payload: dict[str, object]) -> ComparisonReport:
        return ComparisonReport(
            report_id=str(payload["report_id"]),
            k=int(payload["k"]),  # type: ignore[arg-type]
            baseline_edition_id=str(payload["baseline_edition_id"]),
            candidate_edition_id=str(payload["candidate_edition_id"]),
            annotation_digest=str(payload["annotation_digest"]),
            verdict=ReportVerdict(str(payload["verdict"])),
            status=ReportStatus(str(payload["status"])),
            created_at_utc=str(payload["created_at_utc"]),
            total_queries=int(payload["total_queries"]),  # type: ignore[arg-type]
            citable_query_count=int(payload["citable_query_count"]),  # type: ignore[arg-type]
            quarantined_query_count=int(payload["quarantined_query_count"]),  # type: ignore[arg-type]
            citable_strata=tuple(str(x) for x in payload["citable_strata"]),  # type: ignore[arg-type]
            quarantined_strata=tuple(str(x) for x in payload["quarantined_strata"]),  # type: ignore[arg-type]
            baseline_metrics={str(k_): float(v) for k_, v in payload["baseline_metrics"].items()},  # type: ignore[union-attr]
            candidate_metrics={str(k_): float(v) for k_, v in payload["candidate_metrics"].items()},  # type: ignore[union-attr]
            delta_metrics={str(k_): float(v) for k_, v in payload["delta_metrics"].items()},  # type: ignore[union-attr]
            paired_wins=int(payload["paired_wins"]),  # type: ignore[arg-type]
            paired_losses=int(payload["paired_losses"]),  # type: ignore[arg-type]
            paired_ties=int(payload["paired_ties"]),  # type: ignore[arg-type]
            stratum_verdicts=tuple(
                StratumVerdict(
                    stratum_tag=str(item["stratum_tag"]),
                    verdict=ReportVerdict(str(item["verdict"])),
                    total_queries=int(item["total_queries"]),  # type: ignore[arg-type]
                    citable_queries=int(item["citable_queries"]),  # type: ignore[arg-type]
                    excluded_queries=int(item["excluded_queries"]),  # type: ignore[arg-type]
                    exclusion_reasons={str(rk): int(rv) for rk, rv in item["exclusion_reasons"].items()},  # type: ignore[union-attr]
                    exclusions=tuple(
                        StratumExclusion(
                            query_id=str(ex["query_id"]),
                            reasons=tuple(str(r) for r in ex["reasons"]),
                        )
                        for ex in item["exclusions"]  # type: ignore[union-attr]
                    ),
                    baseline_metrics={str(k_): float(v) for k_, v in item["baseline_metrics"].items()},  # type: ignore[union-attr]
                    candidate_metrics={str(k_): float(v) for k_, v in item["candidate_metrics"].items()},  # type: ignore[union-attr]
                    delta_metrics={str(k_): float(v) for k_, v in item["delta_metrics"].items()},  # type: ignore[union-attr]
                )
                for item in payload["stratum_verdicts"]  # type: ignore[union-attr]
            ),
            per_query=tuple(
                QueryComparison(
                    query_id=str(item["query_id"]),
                    stratum_tag=str(item["stratum_tag"]),
                    label_revision=int(item["label_revision"]),  # type: ignore[arg-type]
                    label_lifecycle=LabelLifecycle(str(item["label_lifecycle"])),
                    citable=bool(item["citable"]),
                    exclusion_reasons=tuple(str(r) for r in item["exclusion_reasons"]),
                    baseline={str(k_): float(v) for k_, v in item["baseline"].items()},  # type: ignore[union-attr]
                    candidate={str(k_): float(v) for k_, v in item["candidate"].items()},  # type: ignore[union-attr]
                    delta={str(k_): float(v) for k_, v in item["delta"].items()},  # type: ignore[union-attr]
                )
                for item in payload["per_query"]  # type: ignore[union-attr]
            ),
            invalidated_reason=str(payload.get("invalidated_reason", "")),
        )
