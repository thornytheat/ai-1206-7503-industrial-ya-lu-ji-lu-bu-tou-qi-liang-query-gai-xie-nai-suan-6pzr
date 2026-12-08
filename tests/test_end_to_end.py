"""End-to-end integration tests across pipeline, CLI subcommands, and ThreadingHTTPServer API."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from filter_cloth_query.pipeline import FilterClothQueryEngine
from filter_cloth_query.server import create_http_server


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


class TestEndToEnd(unittest.TestCase):
    """Full-stack verification across sample_data, CLI, rollout propagation, and HTTP API."""

    def test_sample_data_pipeline_acid_mismatch_and_ood_rejection(self) -> None:
        root = _project_root()
        queries = json.loads((root / "sample_data" / "dewatering_queries.json").read_text(encoding="utf-8"))
        engine = FilterClothQueryEngine(db_path=":memory:")
        try:
            # DQ-001: BOM/fullwidth/emoji PP 750B in pH 1.8 should pass PP
            res_pp = engine.expand_query(
                query_text=str(queries[0]["query"]),
                slurry_ph=float(queries[0]["slurry_ph"]),
                slurry_temp_c=float(queries[0]["slurry_temp_c"]),
                eval_time_utc=str(queries[0]["eval_time_utc"]),
            )
            self.assertEqual(res_pp["normalized_spec"]["polymer_family"], "PP")
            self.assertEqual(res_pp["requested_polymer_guard"]["decision"], "ALLOW")
            self.assertFalse(res_pp["calibration"]["ood_rejected"])

            # DQ-002: PA 108 in pH 1.2 strong acid must be blocked
            res_pa = engine.expand_query(
                query_text=str(queries[1]["query"]),
                slurry_ph=float(queries[1]["slurry_ph"]),
                slurry_temp_c=float(queries[1]["slurry_temp_c"]),
                eval_time_utc=str(queries[1]["eval_time_utc"]),
            )
            self.assertEqual(res_pa["requested_polymer_guard"]["decision"], "BLOCK")

            # DQ-005: Irrelevant OOD query must be rejected by free energy
            res_ood = engine.expand_query(
                query_text=str(queries[4]["query"]),
                slurry_ph=float(queries[4]["slurry_ph"]),
                slurry_temp_c=float(queries[4]["slurry_temp_c"]),
                eval_time_utc=str(queries[4]["eval_time_utc"]),
            )
            self.assertTrue(res_ood["calibration"]["ood_rejected"])
            self.assertTrue(engine.trace_log.verify_chain().valid)
        finally:
            engine.close()

    def test_rollout_transition_invalidates_downstream_and_changes_config_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            engine = FilterClothQueryEngine(db_path=Path(tmp_dir) / "e2e.sqlite")
            try:
                r1 = engine.expand_query("750B 250目 18CFM", slurry_ph=2.0, slurry_temp_c=50.0)
                h1 = r1["config_hash"]
                new_payload = json.loads(json.dumps(engine.seed))
                new_payload["edition_id"] = "cloth-dict-2026.07-r2"
                new_payload["syn_edges"].append(
                    {
                        "src": "超细丙纶",
                        "dst": "PP-750B-250M",
                        "weight": -0.11,
                        "relation": "ALIAS",
                        "polymer_tag": "PP",
                        "min_perm_l_m2_s": 40.0,
                        "max_perm_l_m2_s": 140.0,
                    }
                )
                pub = engine.run_rollout_action("publish", "cloth-dict-2026.07-r2", expected_version=2, payload=new_payload)
                act = engine.run_rollout_action(
                    "activate",
                    "cloth-dict-2026.07-r2",
                    expected_version=pub["edition"]["version_seq"],
                )
                self.assertEqual(set(act["invalidated_modules"]), {"weave_syn_graph", "acid_swell_guard", "weave_trace_log"})
                r2 = engine.expand_query("750B 250目 18CFM", slurry_ph=2.0, slurry_temp_c=50.0)
                self.assertNotEqual(r2["config_hash"], h1)
                self.assertFalse(r2["rewrite_plan"]["cache_hit"])
            finally:
                engine.close()

    def test_cli_demo_and_degraded_subcommands_return_valid_json(self) -> None:
        root = _project_root()
        for subcmd in ("demo", "degraded", "governance-demo", "evaluate"):
            proc = subprocess.run(
                [sys.executable, "-m", "filter_cloth_query.cli", subcmd],
                cwd=str(root),
                env={"PYTHONPATH": str(root / "src"), "PATH": "/usr/bin:/bin:/usr/local/bin"},
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertIsInstance(payload, dict)

    def test_cli_expand_and_rollout_status_subcommands(self) -> None:
        root = _project_root()
        proc_exp = subprocess.run(
            [sys.executable, "-m", "filter_cloth_query.cli", "expand", "--query", "750B 250目 18CFM", "--ph", "2.0"],
            cwd=str(root),
            env={"PYTHONPATH": str(root / "src"), "PATH": "/usr/bin:/bin:/usr/local/bin"},
            capture_output=True,
            text=True,
            check=True,
        )
        exp_json = json.loads(proc_exp.stdout)
        self.assertIn("rewrite_plan", exp_json)

        proc_roll = subprocess.run(
            [sys.executable, "-m", "filter_cloth_query.cli", "rollout", "--action", "status"],
            cwd=str(root),
            env={"PYTHONPATH": str(root / "src"), "PATH": "/usr/bin:/bin:/usr/local/bin"},
            capture_output=True,
            text=True,
            check=True,
        )
        roll_json = json.loads(proc_roll.stdout)
        self.assertEqual(roll_json["ledger"]["active_edition_id"], "cloth-dict-2026.06-r1")

    def test_http_server_healthz_routes_expand_and_400_on_malformed_json(self) -> None:
        server = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/routes", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                routes = json.loads(resp.read().decode("utf-8"))
                self.assertGreaterEqual(len(routes["routes"]), 8)

            req_ok = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/query/expand",
                data=json.dumps({"query": "750B 250目 18CFM", "slurry_ph": 2.0}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_ok, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                expanded = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(expanded["requested_polymer_guard"]["decision"], "ALLOW")

            req_bad = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/query/expand",
                data=b"{not-valid-json",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as http_err:
                urllib.request.urlopen(req_bad, timeout=3)
            self.assertEqual(http_err.exception.code, 400)
            err_body = json.loads(http_err.exception.read().decode("utf-8"))
            self.assertEqual(err_body["error"], "MALFORMED_JSON")
        finally:
            server.shutdown()
            server.engine.close()  # type: ignore[attr-defined]
            server.server_close()

    def test_http_server_rollout_conflict_returns_409_and_trace_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            server = create_http_server(host="127.0.0.1", port=0, db_path=str(Path(tmp_dir) / "srv.sqlite"))
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                conflict_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/rollout/transition",
                    data=json.dumps(
                        {
                            "action": "publish",
                            "edition_id": "ed-conflict",
                            "expected_version": 0,
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as err_ctx:
                    urllib.request.urlopen(conflict_req, timeout=3)
                self.assertEqual(err_ctx.exception.code, 409)

                export_path = str(Path(tmp_dir) / "http_trace.json")
                exp_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/trace/export",
                    data=json.dumps({"output_path": export_path}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(exp_req, timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    exp_data = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(exp_data["atomic_replaced"])
            finally:
                server.shutdown()
                server.engine.close()  # type: ignore[attr-defined]
                server.server_close()


    def test_http_server_governance_endpoints_withdraw_and_check(self) -> None:
        server = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            def post(path: str, payload: dict[str, object]) -> tuple[int, dict[str, object]]:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}{path}",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=3) as resp:
                        return resp.status, json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as http_err:
                    return http_err.code, json.loads(http_err.read().decode("utf-8"))

            status, _ = post(
                "/api/eval/annotation/correct",
                {
                    "query_id": "Q-G1",
                    "relevant_grades": {"PP-1": 1.0},
                    "stratum_tag": "STRATUM_HTTP",
                    "idempotency_key": "idem-g1",
                },
            )
            self.assertEqual(status, 200)

            status, report = post(
                "/api/eval/governance/compare",
                {
                    "comparison_id": "HTTP-GOV-1",
                    "baseline_edition_id": "dict-old",
                    "candidate_edition_id": "dict-new",
                    "batch": [
                        {
                            "query_id": "Q-G1",
                            "stratum_tag": "STRATUM_HTTP",
                            "baseline_predictions": ["X"],
                            "candidate_predictions": ["PP-1"],
                        }
                    ],
                },
            )
            self.assertEqual(status, 200)
            self.assertEqual(report["citable_strata"], ["STRATUM_HTTP"])

            # Idempotent replay with the same key must keep the first revision's grades.
            _, replay = post(
                "/api/eval/annotation/correct",
                {
                    "query_id": "Q-G1",
                    "relevant_grades": {"PP-9": 9.0},
                    "stratum_tag": "STRATUM_HTTP",
                    "idempotency_key": "idem-g1",
                },
            )
            self.assertTrue(replay["replayed"])
            self.assertEqual(replay["record"]["relevant_grades"], {"PP-1": 1.0})

            _, check_before = post("/api/eval/governance/check", {"report_id": "HTTP-GOV-1"})
            self.assertTrue(check_before["citable"])

            _, withdrawal = post(
                "/api/eval/annotation/withdraw", {"query_id": "Q-G1", "idempotency_key": "idem-wd-1"}
            )
            self.assertEqual(withdrawal["invalidated_report_ids"], ["HTTP-GOV-1"])

            _, check_after = post("/api/eval/governance/check", {"report_id": "HTTP-GOV-1"})
            self.assertFalse(check_after["citable"])
            self.assertEqual(check_after["status"], "INVALIDATED")

            status_bad, bad_body = post(
                "/api/eval/annotation/withdraw", {"query_id": "Q-G1", "idempotency_key": "idem-wd-2"}
            )
            self.assertEqual(status_bad, 422)
            self.assertEqual(bad_body["error"], "DOMAIN_VALIDATION_ERROR")
        finally:
            server.shutdown()
            server.engine.close()  # type: ignore[attr-defined]
            server.server_close()


if __name__ == "__main__":
    unittest.main()
