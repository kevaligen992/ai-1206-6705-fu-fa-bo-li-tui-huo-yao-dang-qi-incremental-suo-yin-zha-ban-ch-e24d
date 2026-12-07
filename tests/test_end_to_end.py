"""End-to-end integration tests for CLI, HTTP server routes, sample data, and cross-module state."""

import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from anneal_kiln_index.cli import run_degraded_workflow, run_demo_workflow
from anneal_kiln_index.core import LehrWalStore, PersistenceFallbackError
from anneal_kiln_index.server import AnnealKilnApp, create_http_server


class TestEndToEnd(unittest.TestCase):
    def test_cli_demo_workflow_runs_with_sample_data(self) -> None:
        res = run_demo_workflow()
        self.assertEqual(res["mode"], "demo")
        self.assertTrue(res["dag_acyclic"])
        self.assertEqual(res["ingest"]["ingest_report"]["accepted_count"], 6)
        self.assertEqual(res["search"]["seek"]["status"], "OK")
        self.assertGreaterEqual(len(res["search"]["calibration_rank"]["ranked_candidates"]), 1)
        self.assertFalse(res["journal"]["export"]["degraded_export"])
        self.assertTrue(res["journal"]["vouchers"][0]["tonnage_conserved"])

    def test_cli_degraded_workflow_enforces_safety_invariants(self) -> None:
        res = run_degraded_workflow()
        self.assertEqual(res["mode"], "degraded")
        self.assertEqual(res["abort"]["recorded_count"], 2)
        self.assertEqual(res["stale_replay_blocked"]["ingest_report"]["accepted_count"], 0)
        self.assertEqual(res["stale_epoch_conflict"]["http_status"], 409)
        self.assertEqual(res["stale_epoch_conflict"]["error_code"], "ERR_STALE_EPOCH_VERSION")
        for check in res["extreme_logits_checks"]:
            self.assertAlmostEqual(check["prob_sum"], 1.0, places=12)
        self.assertTrue(res["ood_query"]["query_envelope_check"]["ood_rejected"])
        self.assertEqual(res["empty_pool_query"]["seek"]["status"], "ERR_EMPTY_CANDIDATE_POOL")

    def test_in_process_dispatch_valid_and_malformed_requests(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            app = AnnealKilnApp(db_path=Path(tmpdir) / "app.sqlite3", journal_dir=Path(tmpdir) / "j")
            try:
                st, health = app.dispatch("GET", "/healthz")
                self.assertEqual(st, 200)
                self.assertEqual(health["status"], "ok")

                st_r, routes = app.dispatch("GET", "/routes")
                self.assertEqual(st_r, 200)
                self.assertGreaterEqual(len(routes["routes"]), 8)

                st_bad, err_bad = app.dispatch("POST", "/api/lehr/delta", {"kiln_id": "LINE_FLOAT_01", "deltas": "bad"})
                self.assertEqual(st_bad, 400)
                self.assertEqual(err_bad["error_code"], "ERR_INVALID_DELTAS")

                st_nf, err_nf = app.dispatch("GET", "/api/nonexistent")
                self.assertEqual(st_nf, 404)
                self.assertEqual(err_nf["error_code"], "ERR_ROUTE_NOT_FOUND")
            finally:
                app.close()

    def test_live_http_server_roundtrip_and_400_on_malformed_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            app = AnnealKilnApp(db_path=Path(tmpdir) / "http.sqlite3", journal_dir=Path(tmpdir) / "j")
            srv = create_http_server("127.0.0.1", 0, app)
            port = srv.server_address[1]
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    body = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(body["service"], "anneal_kiln_index")

                sample_path = Path(__file__).resolve().parents[1] / "sample_data" / "float_ribbon_schedule.json"
                sample = json.loads(sample_path.read_text(encoding="utf-8"))
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/lehr/delta",
                    data=json.dumps({"kiln_id": sample["kiln_id"], "deltas": sample["deltas"]}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    delta_res = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(delta_res["ingest_report"]["accepted_count"], 6)

                bad_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/lehr/search",
                    data=b"{broken-json",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as http_err:
                    urllib.request.urlopen(bad_req, timeout=3)
                self.assertEqual(http_err.exception.code, 400)
                err_payload = json.loads(http_err.exception.read().decode("utf-8"))
                self.assertEqual(err_payload["error_code"], "ERR_MALFORMED_JSON")
            finally:
                srv.shutdown()
                srv.server_close()
                app.close()

    def test_wal_store_unwritable_parent_blocker_fallback_and_strict_raise(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            blocker_file = Path(tmpdir) / "parent_is_a_file"
            blocker_file.write_text("not a directory", encoding="utf-8")
            unwritable_db = blocker_file / "nested.sqlite3"

            fallback_store = LehrWalStore(unwritable_db, allow_memory_fallback=True)
            self.assertTrue(fallback_store.degraded_fallback)
            ptr = fallback_store.ensure_epoch("LINE_FLOAT_01", "cfg-fallback")
            self.assertEqual(ptr["epoch_version"], 1)
            fallback_store.close()

            with self.assertRaises(PersistenceFallbackError):
                LehrWalStore(unwritable_db, allow_memory_fallback=False)

    def test_cross_module_epoch_switch_abort_and_search_integration(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            app = AnnealKilnApp(db_path=Path(tmpdir) / "flow.sqlite3", journal_dir=Path(tmpdir) / "j")
            try:
                sample_dir = Path(__file__).resolve().parents[1] / "sample_data"
                sched = json.loads((sample_dir / "float_ribbon_schedule.json").read_text(encoding="utf-8"))
                aborts = json.loads((sample_dir / "shatter_abort_stream.json").read_text(encoding="utf-8"))
                kiln_id = sched["kiln_id"]

                app.dispatch("POST", "/api/lehr/delta", {"kiln_id": kiln_id, "deltas": sched["deltas"]})
                _, sw = app.dispatch(
                    "POST",
                    "/api/lehr/epoch/switch",
                    {"kiln_id": kiln_id, "target_epoch_id": "epoch-live-1", "expected_version": 1},
                )
                self.assertEqual(sw["active_slot_count"], 6)

                app.dispatch("POST", "/api/lehr/abort", aborts)
                _, rb = app.dispatch(
                    "POST",
                    "/api/lehr/epoch/rollback",
                    {"kiln_id": kiln_id, "expected_version": sw["pointer"]["epoch_version"]},
                )
                self.assertEqual(rb["active_slot_count"], 4)
                self.assertEqual(rb["purged_tombstone_count"], 2)

                _, search_res = app.dispatch("POST", "/api/lehr/search", sched["search_query"])
                returned_ids = {c["slot_id"] for c in search_res["seek"]["candidates"]}
                self.assertNotIn("SLOT-B-0103", returned_ids)
                self.assertIn("SLOT-B-0104", returned_ids)
            finally:
                app.close()


if __name__ == "__main__":
    unittest.main()
