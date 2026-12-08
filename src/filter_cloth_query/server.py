"""Pure stdlib ThreadingHTTPServer JSON API for filter_cloth_query."""

from __future__ import annotations

import argparse
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from filter_cloth_query.acid_swell_guard import WindowOverlapError
from filter_cloth_query.airperm_unit_norm import AirPermUnitError
from filter_cloth_query.cloth_dict_rollout import (
    InvalidRolloutTransitionError,
    StaleVersionConflictError,
)
from filter_cloth_query.cloth_offline_eval import EvalSample
from filter_cloth_query.cloth_query_parser import ClothQueryParseError
from filter_cloth_query.eval_rollout_governance import (
    CitationInvalidAtCommitError,
    InvalidAnnotationTransitionError,
)
from filter_cloth_query.pipeline import FilterClothQueryEngine
from filter_cloth_query.weave_syn_graph import CyclicRewriteGraphError
from filter_cloth_query.weave_trace_log import TraceExportError

ROUTES_CATALOG: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "summary": "Liveness and dictionary edition status"},
    {"method": "GET", "path": "/routes", "summary": "List available JSON API endpoints"},
    {"method": "GET", "path": "/api/rollout/status", "summary": "Inspect SQLite WAL dictionary ledger"},
    {"method": "POST", "path": "/api/query/expand", "summary": "Parse, normalize, rewrite, guard, and calibrate query"},
    {"method": "POST", "path": "/api/guard/check", "summary": "Check slurry acid/alkali swelling compatibility"},
    {"method": "POST", "path": "/api/calibrate/score", "summary": "Calibrate candidate logits and detect OOD noise"},
    {"method": "POST", "path": "/api/rollout/transition", "summary": "Publish, canary, activate, or rollback edition"},
    {"method": "POST", "path": "/api/eval/run", "summary": "Evaluate MRR, NDCG@k, Recall@k with empty-set isolation"},
    {"method": "POST", "path": "/api/eval/annotation/correct", "summary": "Idempotently correct an annotation revision"},
    {"method": "POST", "path": "/api/eval/annotation/withdraw", "summary": "Withdraw an annotation and invalidate citing reports"},
    {"method": "POST", "path": "/api/eval/governance/compare", "summary": "Paired dictionary A/B report with per-stratum citation verdict"},
    {"method": "POST", "path": "/api/eval/governance/check", "summary": "Re-check whether a published report still supports rollout"},
    {"method": "POST", "path": "/api/trace/export", "summary": "Atomically export SHA-256 hash-chained trace log"},
]


class FilterClothHTTPHandler(BaseHTTPRequestHandler):
    """HTTP JSON request handler backed by a shared FilterClothQueryEngine."""

    server_version = "FilterClothQueryHTTP/0.1"

    @property
    def engine(self) -> FilterClothQueryEngine:
        return self.server.engine  # type: ignore[attr-defined]

    @property
    def engine_lock(self) -> threading.Lock:
        return self.server.engine_lock  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            raise ValueError("Missing Content-Length header")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length <= 0 or length > 2_000_000:
            raise ValueError("Content-Length out of acceptable range (1..2000000)")
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Malformed JSON payload: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/healthz":
            with self.engine_lock:
                status = self.engine.rollout.current_status()
            self._send_json(
                200,
                {
                    "status": "ok",
                    "service": "filter_cloth_query",
                    "fallback_mode": status["fallback_mode"],
                    "ledger": status["ledger"],
                },
            )
            return
        if path == "/routes":
            self._send_json(200, {"routes": ROUTES_CATALOG})
            return
        if path == "/api/rollout/status":
            with self.engine_lock:
                status = self.engine.rollout.current_status()
            self._send_json(200, status)
            return
        self._send_json(404, {"error": "NOT_FOUND", "path": path})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            body = self._read_json_body()
        except ValueError as exc:
            self._send_json(400, {"error": "MALFORMED_JSON", "detail": str(exc)})
            return

        try:
            with self.engine_lock:
                if path == "/api/query/expand":
                    query = body.get("query")
                    if not isinstance(query, str):
                        self._send_json(400, {"error": "INVALID_INPUT", "detail": "'query' string is required"})
                        return
                    result = self.engine.expand_query(
                        query_text=query,
                        slurry_ph=float(body.get("slurry_ph", 7.0)),
                        slurry_temp_c=float(body.get("slurry_temp_c", 35.0)),
                        eval_time_utc=str(body.get("eval_time_utc", "2026-06-15T08:00:00Z")),
                        pressure_pa=float(body.get("pressure_pa", 125.0)),
                    )
                    self._send_json(200, result)
                    return

                if path == "/api/guard/check":
                    candidates = body.get("candidates")
                    if not isinstance(candidates, list):
                        self._send_json(400, {"error": "INVALID_INPUT", "detail": "'candidates' list is required"})
                        return
                    gate_res = self.engine.swell_guard.screen_candidates(
                        candidates=candidates,
                        slurry_ph=float(body.get("slurry_ph", 7.0)),
                        slurry_temp_c=float(body.get("slurry_temp_c", 35.0)),
                        eval_time_utc=str(body.get("eval_time_utc", "2026-06-15T08:00:00Z")),
                        chemical_agents=list(body.get("chemical_agents", [])),
                    )
                    self._send_json(200, gate_res.to_dict())
                    return

                if path == "/api/calibrate/score":
                    candidate_ids = body.get("candidate_ids")
                    logits = body.get("logits")
                    if not isinstance(candidate_ids, list) or not isinstance(logits, list):
                        self._send_json(
                            400,
                            {"error": "INVALID_INPUT", "detail": "'candidate_ids' and 'logits' lists are required"},
                        )
                        return
                    temp = body.get("temperature")
                    summary = self.engine.prob_cal.calibrate_candidates(
                        candidate_ids=[str(x) for x in candidate_ids],
                        logits=[float(x) for x in logits],
                        temperature=float(temp) if temp is not None else None,
                    )
                    self._send_json(200, summary.to_dict())
                    return

                if path == "/api/rollout/transition":
                    action = body.get("action")
                    edition_id = body.get("edition_id")
                    expected_version = body.get("expected_version")
                    if not isinstance(action, str) or not isinstance(edition_id, str) or not isinstance(expected_version, int):
                        self._send_json(
                            400,
                            {
                                "error": "INVALID_INPUT",
                                "detail": "'action', 'edition_id', and integer 'expected_version' are required",
                            },
                        )
                        return
                    res = self.engine.run_rollout_action(
                        action=action,
                        edition_id=edition_id,
                        expected_version=expected_version,
                        canary_percent=int(body.get("canary_percent", 20)),
                        payload=body.get("payload") if isinstance(body.get("payload"), dict) else None,
                        author=str(body.get("author", "http-operator")),
                        reason=str(body.get("reason", "http transition")),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/eval/run":
                    raw_samples = body.get("samples")
                    if not isinstance(raw_samples, list):
                        self._send_json(400, {"error": "INVALID_INPUT", "detail": "'samples' list is required"})
                        return
                    samples = [
                        EvalSample(
                            query_id=str(row["query_id"]),
                            query_text=str(row.get("query_text", "")),
                            predictions=tuple(str(p) for p in row.get("predictions", [])),
                            relevant_grades={
                                str(k_): float(v_) for k_, v_ in row.get("relevant_grades", {}).items()
                            },
                            bucket_tag=str(row.get("bucket_tag", "STANDARD")),
                        )
                        for row in raw_samples
                    ]
                    k_val = int(body.get("k", 5))
                    report = self.engine.evaluator.evaluate_dataset(samples, k=k_val)
                    self._send_json(200, report.to_dict())
                    return

                if path == "/api/eval/annotation/correct":
                    query_id = body.get("query_id")
                    grades = body.get("relevant_grades")
                    stratum_tag = body.get("stratum_tag")
                    idem = body.get("idempotency_key")
                    if (
                        not isinstance(query_id, str)
                        or not isinstance(grades, dict)
                        or not isinstance(stratum_tag, str)
                        or not isinstance(idem, str)
                    ):
                        self._send_json(
                            400,
                            {"error": "INVALID_INPUT", "detail": "'query_id', 'relevant_grades', 'stratum_tag', and 'idempotency_key' are required"},
                        )
                        return
                    result = self.engine.run_governance_action(
                        "correct",
                        query_id=query_id,
                        relevant_grades={str(k_): float(v_) for k_, v_ in grades.items()},
                        stratum_tag=stratum_tag,
                        idempotency_key=idem,
                        actor=str(body.get("actor", "http-reviewer")),
                        note=str(body.get("note", "http annotation correction")),
                    )
                    self._send_json(200, result)
                    return

                if path == "/api/eval/annotation/withdraw":
                    query_id = body.get("query_id")
                    idem = body.get("idempotency_key")
                    if not isinstance(query_id, str) or not isinstance(idem, str):
                        self._send_json(
                            400,
                            {"error": "INVALID_INPUT", "detail": "'query_id' and 'idempotency_key' strings are required"},
                        )
                        return
                    result = self.engine.run_governance_action(
                        "withdraw",
                        query_id=query_id,
                        idempotency_key=idem,
                        actor=str(body.get("actor", "http-reviewer")),
                        note=str(body.get("note", "http annotation withdrawal")),
                    )
                    self._send_json(200, result)
                    return

                if path == "/api/eval/governance/compare":
                    comparison_id = body.get("comparison_id")
                    batch = body.get("batch")
                    baseline_edition_id = body.get("baseline_edition_id")
                    candidate_edition_id = body.get("candidate_edition_id")
                    if (
                        not isinstance(comparison_id, str)
                        or not isinstance(batch, list)
                        or not isinstance(baseline_edition_id, str)
                        or not isinstance(candidate_edition_id, str)
                    ):
                        self._send_json(
                            400,
                            {"error": "INVALID_INPUT", "detail": "'comparison_id', 'baseline_edition_id', 'candidate_edition_id', and 'batch' list are required"},
                        )
                        return
                    result = self.engine.run_governance_action(
                        "compare",
                        comparison_id=comparison_id,
                        baseline_edition_id=baseline_edition_id,
                        candidate_edition_id=candidate_edition_id,
                        batch=batch,
                        persist=bool(body.get("persist", True)),
                    )
                    self._send_json(200, result)
                    return

                if path == "/api/eval/governance/check":
                    report_id = body.get("report_id")
                    if not isinstance(report_id, str):
                        self._send_json(400, {"error": "INVALID_INPUT", "detail": "'report_id' string is required"})
                        return
                    result = self.engine.run_governance_action("check", report_id=report_id)
                    self._send_json(200, result)
                    return

                if path == "/api/trace/export":
                    output_path = body.get("output_path", "/tmp/filter_cloth_trace.json")
                    fallback_path = body.get("fallback_path")
                    receipt = self.engine.trace_log.export_json_atomic(
                        output_path=str(output_path),
                        fallback_path=str(fallback_path) if fallback_path else None,
                    )
                    self._send_json(200, receipt.to_dict())
                    return

            self._send_json(404, {"error": "NOT_FOUND", "path": path})
        except StaleVersionConflictError as exc:
            self._send_json(409, {"error": "STALE_VERSION_CONFLICT", "detail": str(exc)})
        except CitationInvalidAtCommitError as exc:
            self._send_json(
                409,
                {"error": "CITATION_INVALID_AT_COMMIT", "detail": str(exc), "stale_citations": exc.stale_citations},
            )
        except (
            ClothQueryParseError,
            AirPermUnitError,
            CyclicRewriteGraphError,
            WindowOverlapError,
            InvalidRolloutTransitionError,
            InvalidAnnotationTransitionError,
            ValueError,
            TypeError,
        ) as exc:
            self._send_json(422, {"error": "DOMAIN_VALIDATION_ERROR", "detail": str(exc)})
        except TraceExportError as exc:
            self._send_json(500, {"error": exc.code, "detail": exc.message})


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    db_path: str | None = None,
) -> ThreadingHTTPServer:
    effective_db = db_path or os.environ.get("FCQ_DB_PATH", ":memory:")
    engine = FilterClothQueryEngine(
        db_path=effective_db,
        rules_path=os.environ.get("FCQ_RULES_PATH"),
        seed_path=os.environ.get("FCQ_SEED_PATH"),
    )
    httpd = ThreadingHTTPServer((host, port), FilterClothHTTPHandler)
    httpd.engine = engine  # type: ignore[attr-defined]
    httpd.engine_lock = threading.Lock()  # type: ignore[attr-defined]
    return httpd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Filter cloth query HTTP server")
    parser.add_argument("--host", default=os.environ.get("FCQ_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("FCQ_PORT", "8000")))
    parser.add_argument("--db-path", default=os.environ.get("FCQ_DB_PATH", ":memory:"))
    args = parser.parse_args(argv)

    server = create_http_server(host=args.host, port=args.port, db_path=args.db_path)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.engine.close()  # type: ignore[attr-defined]
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
