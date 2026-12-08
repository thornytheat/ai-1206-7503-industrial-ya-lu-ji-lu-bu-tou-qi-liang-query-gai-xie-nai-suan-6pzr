"""Structured JSON CLI entrypoint for filter_cloth_query."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from filter_cloth_query.acid_swell_guard import AcidSwellGuardService, PolicyWindow
from filter_cloth_query.cloth_dict_rollout import StaleVersionConflictError
from filter_cloth_query.cloth_query_parser import verify_span_roundtrip
from filter_cloth_query.eval_rollout_governance import EvalRolloutGovernanceService
from filter_cloth_query.filter_prob_cal import verify_against_decimal_oracle
from filter_cloth_query.pipeline import FilterClothQueryEngine
from filter_cloth_query.weave_syn_graph import SynEdge, WeaveSynGraphService


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def run_demo(db_path: str = ":memory:") -> dict[str, object]:
    root = _project_root()
    engine = FilterClothQueryEngine(db_path=db_path)
    try:
        queries = json.loads((root / "sample_data" / "dewatering_queries.json").read_text(encoding="utf-8"))
        first_case = queries[0]
        expansion = engine.expand_query(
            query_text=str(first_case["query"]),
            slurry_ph=float(first_case["slurry_ph"]),
            slurry_temp_c=float(first_case["slurry_temp_c"]),
            eval_time_utc=str(first_case["eval_time_utc"]),
        )
        eval_report = engine.evaluate_file(root / "sample_data" / "eval_golden_set.json", k=5)
        chain_check = engine.trace_log.verify_chain().to_dict()
        return {
            "mode": "demo",
            "case_id": first_case["case_id"],
            "expansion": expansion,
            "offline_eval": eval_report,
            "trace_chain": chain_check,
        }
    finally:
        engine.close()


def run_degraded() -> dict[str, object]:
    root = _project_root()
    dirty_lex = json.loads((root / "sample_data" / "cloth_lexicon_dirty.json").read_text(encoding="utf-8"))
    queries = json.loads((root / "sample_data" / "dewatering_queries.json").read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as tmp_dir:
        blocker = Path(tmp_dir) / "blocker_regular_file"
        blocker.write_text("unwritable parent blocker", encoding="utf-8")
        engine = FilterClothQueryEngine(db_path=blocker / "nested.sqlite")
        try:
            # 1. Mixed encoding/BOM/zero-width/emoji offset verification
            dq1 = engine.parser.parse(str(queries[0]["query"]))
            roundtrip_ok = all(verify_span_roundtrip(dq1.original_text, tok) for tok in dq1.tokens)

            # 2. Cyclic synonym graph condensation
            cyc_edges = [
                SynEdge(
                    src=str(e["src"]),
                    dst=str(e["dst"]),
                    weight=float(e["weight"]),
                    relation=str(e["relation"]),
                    polymer_tag=str(e["polymer_tag"]),
                )
                for e in dirty_lex["cyclic_syn_edges"]
            ]
            cyc_graph = WeaveSynGraphService(edges=cyc_edges, strict_acyclic=False)
            cyc_plan = cyc_graph.plan_rewrites(["750B"])

            # 3. Overlapping UTC policy window detection
            ov_windows = [PolicyWindow(**w) for w in dirty_lex["overlapping_policy_windows"]]
            ov_guard = AcidSwellGuardService(windows=ov_windows, strict_overlap=False)

            # 4. Acid swell mismatch (PA in pH 1.2) & OOD noise query
            acid_block = engine.expand_query(
                query_text=str(queries[1]["query"]),
                slurry_ph=float(queries[1]["slurry_ph"]),
                slurry_temp_c=float(queries[1]["slurry_temp_c"]),
                eval_time_utc=str(queries[1]["eval_time_utc"]),
            )
            ood_reject = engine.expand_query(
                query_text=str(queries[4]["query"]),
                slurry_ph=float(queries[4]["slurry_ph"]),
                slurry_temp_c=float(queries[4]["slurry_temp_c"]),
                eval_time_utc=str(queries[4]["eval_time_utc"]),
            )

            # 5. Extreme ±500 logits stability vs Decimal oracle
            probes = []
            for p in dirty_lex["extreme_logit_probes"]:
                prob_err, lse_err = verify_against_decimal_oracle(p["logits"], temperature=float(p["temperature"]))
                probes.append({"probe_id": p["probe_id"], "max_prob_err": prob_err, "lse_err": lse_err})

            # 6. Stale optimistic lock rejection
            stale_caught = False
            try:
                engine.rollout.publish_draft("cloth-dict-stale", engine.seed, expected_version=0)
            except StaleVersionConflictError:
                stale_caught = True

            # 7. Degenerate evaluation bucket safety
            eval_report = engine.evaluate_file(root / "sample_data" / "eval_golden_set.json", k=5)

            return {
                "mode": "degraded",
                "db_fallback_mode": engine.rollout.fallback_mode,
                "db_warning": engine.rollout.warning,
                "offset_roundtrip_ok": roundtrip_ok,
                "parser_anomalies": list(dq1.anomalies),
                "cyclic_graph_report": cyc_plan.cycle_report.to_dict(),
                "window_overlap_conflicts": [c.to_dict() for c in ov_guard.overlap_conflicts],
                "acid_mismatch_guard": acid_block["requested_polymer_guard"],
                "ood_calibration": ood_reject["calibration"],
                "extreme_logit_probes": probes,
                "stale_version_rejected": stale_caught,
                "eval_buckets": eval_report["bucket_breakdown"],
            }
        finally:
            engine.close()


def run_governance_demo(db_path: str = ":memory:") -> dict[str, object]:
    """Drive the four governance constraints end-to-end on the bundled scenario file."""
    root = _project_root()
    scenario_path = root / "sample_data" / "eval_governance_scenario.json"
    engine = FilterClothQueryEngine(db_path=db_path)
    try:
        scenario = json.loads(scenario_path.read_text(encoding="utf-8"))
        report_v1 = engine.governance_compare_file(scenario_path)
        report_id = str(scenario["comparison_id"])
        check_v1 = engine.run_governance_action("check", report_id=report_id)

        # An annotation withdrawal lands concurrently with the release window.
        withdrawal = engine.run_governance_action(
            "withdraw",
            query_id="Q-WITH-01",
            idempotency_key="wd-Q-WITH-01-demo",
            note="label provenance challenged during release review",
        )
        check_after_withdrawal = engine.run_governance_action("check", report_id=report_id)

        # Replaying the identical withdrawal request must not apply a second time.
        withdrawal_retry = engine.run_governance_action(
            "withdraw",
            query_id="Q-WITH-01",
            idempotency_key="wd-Q-WITH-01-demo",
        )

        # Rebuild the report after the withdrawal: the affected work condition is removed from
        # the batch rather than silently averaged around. Fully-labeled strata stay citable,
        # while the unlabeled emerging condition remains quarantined inside its own stratum.
        rebased_batch = [
            row for row in scenario["batch"]
            if row.get("stratum_tag") != "HIGH_TEMP_CAUSTIC"
        ]
        report_v2 = engine.run_governance_action(
            "compare",
            comparison_id=f"{report_id}-rebased",
            baseline_edition_id=str(scenario["baseline_edition_id"]),
            candidate_edition_id=str(scenario["candidate_edition_id"]),
            batch=rebased_batch,
        )
        return {
            "mode": "governance-demo",
            "initial_report": report_v1,
            "initial_citation_check": check_v1,
            "withdrawal": withdrawal,
            "withdrawal_retry": withdrawal_retry,
            "citation_check_after_withdrawal": check_after_withdrawal,
            "rebased_report": report_v2,
        }
    finally:
        engine.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="filter_cloth_query.cli", description="Industrial filter cloth query CLI")
    parser.add_argument("--db-path", default=":memory:", help="SQLite WAL path or :memory:")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run clean end-to-end demonstration")
    sub.add_parser("degraded", help="Run dirty/degraded boundary scenarios")
    sub.add_parser("governance-demo", help="Run eval citation governance scenario demo")

    p_exp = sub.add_parser("expand", help="Parse, normalize, rewrite, guard, and calibrate a query")
    p_exp.add_argument("--query", required=True)
    p_exp.add_argument("--ph", type=float, default=7.0)
    p_exp.add_argument("--temp", type=float, default=35.0)
    p_exp.add_argument("--eval-time", default="2026-06-15T08:00:00Z")
    p_exp.add_argument("--pressure-pa", type=float, default=125.0)

    p_roll = sub.add_parser("rollout", help="Manage cloth dictionary rollout transitions")
    p_roll.add_argument("--action", required=True, choices=["status", "publish", "canary", "activate", "rollback"])
    p_roll.add_argument("--edition-id", default="cloth-dict-2026.06-r2")
    p_roll.add_argument("--expected-version", type=int, default=2)
    p_roll.add_argument("--canary-percent", type=int, default=25)
    p_roll.add_argument("--author", default="cli-operator")
    p_roll.add_argument("--reason", default="cli rollout transition")

    p_eval = sub.add_parser("evaluate", help="Run offline ranking evaluation on JSON dataset")
    p_eval.add_argument("--dataset", default=str(_project_root() / "sample_data" / "eval_golden_set.json"))
    p_eval.add_argument("--k", type=int, default=5)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        out = run_demo(db_path=args.db_path)
    elif args.command == "degraded":
        out = run_degraded()
    elif args.command == "governance-demo":
        out = run_governance_demo(db_path=args.db_path)
    else:
        engine = FilterClothQueryEngine(db_path=args.db_path)
        try:
            if args.command == "expand":
                out = engine.expand_query(
                    query_text=args.query,
                    slurry_ph=args.ph,
                    slurry_temp_c=args.temp,
                    eval_time_utc=args.eval_time,
                    pressure_pa=args.pressure_pa,
                )
            elif args.command == "rollout":
                out = engine.run_rollout_action(
                    action=args.action,
                    edition_id=args.edition_id,
                    expected_version=args.expected_version,
                    canary_percent=args.canary_percent,
                    author=args.author,
                    reason=args.reason,
                )
            elif args.command == "evaluate":
                out = engine.evaluate_file(args.dataset, k=args.k)
            else:
                parser.error(f"Unknown command: {args.command}")
                return 2
        finally:
            engine.close()

    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
