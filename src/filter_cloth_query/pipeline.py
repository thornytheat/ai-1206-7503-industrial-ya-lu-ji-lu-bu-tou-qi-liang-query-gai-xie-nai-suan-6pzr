"""End-to-end orchestrator connecting all eight filter cloth query and governance modules."""

from __future__ import annotations

import json
import math
from pathlib import Path

from filter_cloth_query.acid_swell_guard import AcidSwellGuardService, GateDecision, PolicyWindow
from filter_cloth_query.airperm_unit_norm import AirPermUnitNormService
from filter_cloth_query.cloth_dict_rollout import ClothDictRolloutService
from filter_cloth_query.cloth_offline_eval import ClothOfflineEvalService, EvalSample
from filter_cloth_query.cloth_query_parser import ClothQueryParserService, TokenKind
from filter_cloth_query.eval_rollout_governance import EvalRolloutGovernanceService
from filter_cloth_query.filter_prob_cal import CalibrationConfig, FilterProbCalService
from filter_cloth_query.weave_syn_graph import SynEdge, WeaveSynGraphService
from filter_cloth_query.weave_trace_log import WeaveTraceLogService


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


class FilterClothQueryEngine:
    """Orchestrates parsing, unit norm, graph rewrite, acid swell gate, calibration, rollout, and tracing."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        rules_path: str | Path | None = None,
        seed_path: str | Path | None = None,
    ) -> None:
        root = _default_project_root()
        self.rules_path = Path(rules_path) if rules_path else root / "configs" / "filter_rules.json"
        self.seed_path = Path(seed_path) if seed_path else root / "configs" / "cloth_seed.json"

        self.rules = json.loads(self.rules_path.read_text(encoding="utf-8"))
        self.seed = json.loads(self.seed_path.read_text(encoding="utf-8"))

        self.parser = ClothQueryParserService()
        self.unit_norm = AirPermUnitNormService()

        cal_cfg = self.rules.get("calibration", {})
        self.prob_cal = FilterProbCalService(
            CalibrationConfig(
                temperature=float(cal_cfg.get("temperature", 1.35)),
                energy_threshold=float(cal_cfg.get("energy_threshold", -1.8)),
                min_confidence=float(cal_cfg.get("min_confidence", 0.36)),
            )
        )
        self.evaluator = ClothOfflineEvalService()
        self.trace_log = WeaveTraceLogService(config_hash="bootstrap")
        self.syn_graph = WeaveSynGraphService(
            edges=self._build_edges(self.seed.get("syn_edges", [])),
            beam_width=int(self.rules.get("beam_width", 4)),
            max_steps=int(self.rules.get("max_rewrite_steps", 4)),
            length_penalty_alpha=float(self.rules.get("length_penalty_alpha", 0.65)),
            no_repeat_ngram_size=int(self.rules.get("no_repeat_ngram_size", 2)),
        )
        self.swell_guard = AcidSwellGuardService(
            windows=self._build_windows(self.seed.get("policy_windows", [])),
            polymer_limits=self.rules.get("polymer_limits"),
            config_hash=self.syn_graph.config_hash,
        )
        self.rollout = ClothDictRolloutService(
            db_path=db_path,
            syn_graph=self.syn_graph,
            swell_guard=self.swell_guard,
            trace_log=self.trace_log,
        )
        governance_db = ":memory:" if str(db_path) == ":memory:" else str(Path(db_path).with_suffix(".governance.sqlite"))
        self.governance = EvalRolloutGovernanceService(db_path=governance_db, k=5)
        self._bootstrap_seed_edition()

    def close(self) -> None:
        self.governance.close()
        self.rollout.close()

    @staticmethod
    def _build_edges(raw_edges: list[dict[str, object]]) -> list[SynEdge]:
        return [
            SynEdge(
                src=str(item["src"]),
                dst=str(item["dst"]),
                weight=float(item.get("weight", -0.15)),
                relation=str(item.get("relation", "ALIAS")),
                polymer_tag=str(item.get("polymer_tag", "ANY")),
                min_perm_l_m2_s=float(item.get("min_perm_l_m2_s", 0.0)),
                max_perm_l_m2_s=float(item.get("max_perm_l_m2_s", 10000.0)),
            )
            for item in raw_edges
        ]

    @staticmethod
    def _build_windows(raw_windows: list[dict[str, object]]) -> list[PolicyWindow]:
        return [
            PolicyWindow(
                policy_id=str(item["policy_id"]),
                version=int(item.get("version", 1)),
                polymer_family=str(item["polymer_family"]),
                ph_min=float(item["ph_min"]),
                ph_max=float(item["ph_max"]),
                max_temp_c=float(item["max_temp_c"]),
                start_utc=str(item["start_utc"]),
                end_utc=str(item["end_utc"]),
                action=str(item.get("action", "BLOCK")),
                severity=str(item.get("severity", "HIGH")),
            )
            for item in raw_windows
        ]

    def _bootstrap_seed_edition(self) -> None:
        status = self.rollout.current_status()
        if status["editions_count"] == 0:
            edition_id = str(self.seed.get("edition_id", "cloth-dict-2026.06-r1"))
            self.rollout.publish_draft(
                edition_id=edition_id,
                payload=self.seed,
                expected_version=0,
                author=str(self.seed.get("author", "dewatering-process-team")),
                notes=str(self.seed.get("notes", "bootstrap seed dictionary")),
                timestamp_utc="2026-06-01T00:00:00Z",
            )
            res = self.rollout.activate_edition(
                edition_id=edition_id,
                expected_version=1,
                actor="bootstrap",
                reason="initial dictionary activation",
                timestamp_utc="2026-06-01T00:00:01Z",
            )
            self._apply_edition_payload(self.seed, res.edition.config_hash)
        else:
            ledger = status["ledger"]
            if ledger:
                active_id = str(ledger["active_edition_id"])
                payload = self.rollout.get_edition_payload(active_id) or self.seed
                self._apply_edition_payload(payload, str(ledger["config_hash"]))

    def _apply_edition_payload(self, payload: dict[str, object], config_hash: str) -> None:
        raw_edges = payload.get("syn_edges", [])
        raw_windows = payload.get("policy_windows", [])
        self.syn_graph.load_graph(self._build_edges(list(raw_edges)), config_hash=config_hash)
        self.swell_guard.load_windows(self._build_windows(list(raw_windows)), config_hash=config_hash)
        self.trace_log.invalidate_cache(new_config_hash=config_hash)

    def _score_candidates(
        self,
        spec_polymer: str,
        spec_weave: str,
        target_perm: float | None,
        target_micron: float | None,
        rewritten_tokens: set[str],
        candidates: list[dict[str, object]],
    ) -> tuple[list[str], list[float]]:
        if spec_polymer == "UNKNOWN" and not rewritten_tokens and target_perm is None and target_micron is None:
            return [str(c["sku"]) for c in candidates], [-4.3 for _ in candidates]

        ids: list[str] = []
        logits: list[float] = []
        for cand in candidates:
            sku = str(cand["sku"])
            poly = str(cand["polymer"])
            weave = str(cand["weave"])
            perm = float(cand["perm_l_m2_s"])
            micron = float(cand["micron_um"])
            score = float(cand.get("base_logit", 1.5))

            if spec_polymer != "UNKNOWN":
                score += 2.2 if poly == spec_polymer else -1.6
            if spec_weave != "UNKNOWN":
                score += 1.0 if weave == spec_weave else -0.4
            if target_perm is not None:
                rel_diff = abs(perm - target_perm) / max(10.0, target_perm)
                score += max(-2.5, 1.4 - 2.0 * rel_diff)
            if target_micron is not None:
                ratio = abs(math.log(max(1.0, micron)) - math.log(max(1.0, target_micron)))
                score += max(-2.0, 1.1 - 1.8 * ratio)
            if any(poly in tok for tok in rewritten_tokens):
                score += 0.65

            if spec_polymer == "UNKNOWN" and not any(
                kw in tok for tok in rewritten_tokens for kw in ("PP", "PET", "PA", "PTFE", "斜纹", "缎纹", "平纹", "滤布")
            ):
                score -= 5.8

            ids.append(sku)
            logits.append(round(score, 4))
        return ids, logits

    def expand_query(
        self,
        query_text: str,
        slurry_ph: float = 7.0,
        slurry_temp_c: float = 35.0,
        eval_time_utc: str = "2026-06-15T08:00:00Z",
        pressure_pa: float = 125.0,
    ) -> dict[str, object]:
        parsed = self.parser.parse(query_text)
        spec = self.unit_norm.normalize_tokens(parsed.tokens, pressure_pa=pressure_pa)

        seed_tokens = [
            tok.normalized
            for tok in parsed.tokens
            if tok.kind in {
                TokenKind.CLOTH_GRADE,
                TokenKind.POLYMER_CODE,
                TokenKind.WEAVE_PATTERN,
                TokenKind.TERM,
            }
        ]
        target_perm = spec.permeability.l_m2_s if spec.permeability else None
        target_micron = spec.aperture.micron_um if spec.aperture else None
        rewrite_plan = self.syn_graph.plan_rewrites(seed_tokens, target_perm_l_m2_s=target_perm)

        rewritten_tokens: set[str] = set(seed_tokens)
        for hyp in rewrite_plan.hypotheses:
            rewritten_tokens.update(hyp.tokens)

        chem_agents = [tok.normalized for tok in parsed.tokens if tok.kind == TokenKind.CHEMICAL_AGENT]
        ledger = self.rollout.current_status().get("ledger") or {}
        active_id = str(ledger.get("active_edition_id", self.seed.get("edition_id")))
        active_payload = self.rollout.get_edition_payload(active_id) or self.seed
        candidates = list(active_payload.get("catalog_candidates", self.seed.get("catalog_candidates", [])))

        gate_result = self.swell_guard.screen_candidates(
            candidates=candidates,
            slurry_ph=spec.ph_value if spec.ph_value is not None else slurry_ph,
            slurry_temp_c=spec.temperature_c if spec.temperature_c is not None else slurry_temp_c,
            eval_time_utc=eval_time_utc,
            chemical_agents=chem_agents,
        )

        # Evaluate query's primary requested polymer directly so explicit mismatches are reported.
        requested_guard = None
        if spec.polymer_family != "UNKNOWN":
            req_assess, _ = self.swell_guard.evaluate_candidate(
                candidate_id=f"QUERY:{spec.grade_code or spec.polymer_family}",
                polymer_family=spec.polymer_family,
                slurry_ph=spec.ph_value if spec.ph_value is not None else slurry_ph,
                slurry_temp_c=spec.temperature_c if spec.temperature_c is not None else slurry_temp_c,
                eval_time_utc=eval_time_utc,
                chemical_agents=chem_agents,
            )
            requested_guard = req_assess.to_dict()

        approved_ids = {item.candidate_id for item in gate_result.approved}
        filtered_candidates = [c for c in candidates if str(c["sku"]) in approved_ids]

        cand_ids, logits = self._score_candidates(
            spec_polymer=spec.polymer_family,
            spec_weave=spec.weave.weave_type.value,
            target_perm=target_perm,
            target_micron=target_micron,
            rewritten_tokens=rewritten_tokens,
            candidates=filtered_candidates or candidates,
        )
        cal_summary = self.prob_cal.calibrate_candidates(cand_ids, logits)

        blocked_polymers = sorted({item.polymer_family for item in gate_result.intercepted})
        if requested_guard and requested_guard["decision"] == GateDecision.BLOCK.value:
            if spec.polymer_family not in blocked_polymers:
                blocked_polymers.append(spec.polymer_family)

        top_rewrites = [
            " -> ".join(h.tokens) for h in rewrite_plan.hypotheses[:3]
        ]
        receipt = self.trace_log.append_receipt(
            query_digest=parsed.digest,
            rewrite_summary=top_rewrites,
            blocked_polymers=blocked_polymers,
            ood_rejected=cal_summary.ood_rejected,
            config_hash=self.syn_graph.config_hash,
            timestamp_utc=eval_time_utc,
        )

        return {
            "edition_id": active_id,
            "config_hash": self.syn_graph.config_hash,
            "parse": parsed.to_dict(),
            "normalized_spec": spec.to_dict(),
            "rewrite_plan": rewrite_plan.to_dict(),
            "requested_polymer_guard": requested_guard,
            "acid_swell_gate": gate_result.to_dict(),
            "calibration": cal_summary.to_dict(),
            "trace_receipt": receipt.to_dict(),
        }

    def run_rollout_action(
        self,
        action: str,
        edition_id: str,
        expected_version: int,
        canary_percent: int = 20,
        payload: dict[str, object] | None = None,
        author: str = "process-engineer",
        reason: str = "cli/api transition",
    ) -> dict[str, object]:
        act = action.lower().strip()
        if act == "status":
            return self.rollout.current_status()
        if act == "publish":
            body = payload or self.seed
            res = self.rollout.publish_draft(
                edition_id=edition_id,
                payload=body,
                expected_version=expected_version,
                author=author,
                notes=reason,
            )
            return res.to_dict()
        if act == "canary":
            res = self.rollout.promote_canary(
                edition_id=edition_id,
                canary_percent=canary_percent,
                expected_version=expected_version,
                actor=author,
                reason=reason,
            )
            ed_payload = self.rollout.get_edition_payload(edition_id) or self.seed
            self._apply_edition_payload(ed_payload, res.edition.config_hash)
            return res.to_dict()
        if act == "activate":
            res = self.rollout.activate_edition(
                edition_id=edition_id,
                expected_version=expected_version,
                actor=author,
                reason=reason,
            )
            ed_payload = self.rollout.get_edition_payload(edition_id) or self.seed
            self._apply_edition_payload(ed_payload, res.edition.config_hash)
            return res.to_dict()
        if act == "rollback":
            res = self.rollout.rollback_to_edition(
                target_edition_id=edition_id,
                expected_version=expected_version,
                actor=author,
                reason=reason,
            )
            ed_payload = self.rollout.get_edition_payload(edition_id) or self.seed
            self._apply_edition_payload(ed_payload, res.edition.config_hash)
            return res.to_dict()
        raise ValueError(f"Unsupported rollout action: {action}")

    def evaluate_file(self, dataset_path: str | Path, k: int = 5) -> dict[str, object]:
        rows = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
        samples = [
            EvalSample(
                query_id=str(row["query_id"]),
                query_text=str(row["query_text"]),
                predictions=tuple(str(p) for p in row.get("predictions", [])),
                relevant_grades={str(key): float(val) for key, val in row.get("relevant_grades", {}).items()},
                bucket_tag=str(row.get("bucket_tag", "STANDARD")),
            )
            for row in rows
        ]
        return self.evaluator.evaluate_dataset(samples, k=k).to_dict()

    def governance_compare_file(self, scenario_path: str | Path) -> dict[str, object]:
        """Seed annotations from a scenario file, run the paired A/B comparison, and return the report."""
        scenario = json.loads(Path(scenario_path).read_text(encoding="utf-8"))
        for annotation in scenario.get("annotations", []):
            self.governance.correct_annotation(
                query_id=str(annotation["query_id"]),
                relevant_grades={str(sku): float(rel) for sku, rel in annotation["relevant_grades"].items()},
                stratum_tag=str(annotation["stratum_tag"]),
                idempotency_key=str(annotation["idempotency_key"]),
            )
        report = self.governance.run_comparison(
            comparison_id=str(scenario["comparison_id"]),
            baseline_edition_id=str(scenario["baseline_edition_id"]),
            candidate_edition_id=str(scenario["candidate_edition_id"]),
            batch=list(scenario["batch"]),
        )
        return report.to_dict()

    def run_governance_action(self, action: str, **kwargs: object) -> dict[str, object]:
        """Dispatch annotation correction, withdrawal, comparison, or citation-check operations."""
        act = action.lower().strip()
        if act == "correct":
            result = self.governance.correct_annotation(
                query_id=str(kwargs["query_id"]),
                relevant_grades=dict(kwargs["relevant_grades"]),  # type: ignore[arg-type]
                stratum_tag=str(kwargs["stratum_tag"]),
                idempotency_key=str(kwargs["idempotency_key"]),
                actor=str(kwargs.get("actor", "annotation-reviewer")),
                note=str(kwargs.get("note", "annotation correction")),
            )
            return result.to_dict()
        if act == "withdraw":
            result = self.governance.withdraw_annotation(
                query_id=str(kwargs["query_id"]),
                idempotency_key=str(kwargs["idempotency_key"]),
                actor=str(kwargs.get("actor", "annotation-reviewer")),
                note=str(kwargs.get("note", "annotation withdrawn")),
            )
            return result.to_dict()
        if act == "compare":
            report = self.governance.run_comparison(
                comparison_id=str(kwargs["comparison_id"]),
                baseline_edition_id=str(kwargs["baseline_edition_id"]),
                candidate_edition_id=str(kwargs["candidate_edition_id"]),
                batch=list(kwargs["batch"]),  # type: ignore[arg-type]
                persist=bool(kwargs.get("persist", True)),
            )
            return report.to_dict()
        if act == "check":
            return self.governance.check_citation(str(kwargs["report_id"])).to_dict()
        raise ValueError(f"Unsupported governance action: {action}")
