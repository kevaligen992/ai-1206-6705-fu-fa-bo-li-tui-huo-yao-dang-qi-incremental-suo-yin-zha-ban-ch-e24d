"""Tests for candidate credentials: idempotent issuance, fence/version race guards,
system adjudication with strike/score-drift basis, and ledger/HTTP query surfaces."""

import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from anneal_kiln_index.candidate_credential import (
    CandidateCredentialService,
    CredentialVerdict,
    ReuseScope,
)
from anneal_kiln_index.core import (
    CredentialIssuanceRaceError,
    CredentialNotFoundError,
)
from anneal_kiln_index.kiln_slot_seek import KilnSeekQuery
from anneal_kiln_index.server import AnnealKilnApp


KILN_ID = "LINE_FLOAT_01"
SAMPLE_DIR = Path(__file__).resolve().parents[1] / "sample_data"

B_QUERY = {
    "kiln_id": KILN_ID,
    "zone": "B",
    "thickness_mm": 5.0,
    "width_mm": 2440,
    "ramp_c_per_min": 3.5,
    "desired_thermal_profile": [510.0, 495.0, 480.0, 466.0],
    "top_k": 5,
}


def _b_slot(seq: int, slot_id: str, exposure_rank: int, profile=None) -> dict:
    return {
        "seq": seq,
        "slot_id": slot_id,
        "kiln_id": KILN_ID,
        "zone": "B",
        "thickness_mm": 5.0,
        "width_mm": 2440,
        "ramp_c_per_min": 3.5,
        "target_temp_c": 510.0,
        "tonnage": "120.000",
        "window_start": "2026-12-06T08:00:00Z",
        "window_end": "2026-12-06T12:00:00Z",
        "exposure_rank": exposure_rank,
        "thermal_profile": list(profile or (510.0, 495.0, 480.0, 466.0)),
        "sensor_series": [3.2, 3.3],
        "residual_stress_mpa": 3.2,
        "edge_bow_mm": 0.20,
    }


def _abort(slot_id: str, tombstone_seq: int, reason: str = "SHATTER_THERMAL_SHOCK") -> dict:
    return {
        "tombstone_seq": tombstone_seq,
        "slot_id": slot_id,
        "kiln_id": KILN_ID,
        "zone": "B",
        "reason_code": reason,
        "cullet_tonnage": "120.000",
        "abort_utc": "2026-12-06T09:10:00Z",
        "operator_id": "OP_TEST_GUARD",
    }


def _three_slot_schedule() -> list[dict]:
    # Same strict thickness/width bands as the query; IPS exposure ranks and thermal vectors
    # make the RRF channel ranks sensitive to removing any sibling slot.
    return [
        _b_slot(1, "B1", exposure_rank=1, profile=(510.0, 495.0, 480.0, 466.0)),
        _b_slot(2, "B2", exposure_rank=5, profile=(505.0, 490.0, 475.0, 460.0)),
        _b_slot(3, "B3", exposure_rank=9, profile=(490.0, 470.0, 450.0, 440.0)),
    ]


class TestCandidateCredentialHttp(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmpdir = Path(self._tmp.name)
        self.app = AnnealKilnApp(
            db_path=self.tmpdir / "cred.sqlite3",
            journal_dir=self.tmpdir / "journals",
        )
        sample = json.loads((SAMPLE_DIR / "float_ribbon_schedule.json").read_text(encoding="utf-8"))
        self.sample = sample
        self.app.dispatch("POST", "/api/lehr/delta", {"kiln_id": KILN_ID, "deltas": sample["deltas"]})
        ptr = self.app.epoch_ctl.get_or_init_pointer(KILN_ID)
        _, self.switch_res = self.app.dispatch(
            "POST",
            "/api/lehr/epoch/switch",
            {
                "kiln_id": KILN_ID,
                "target_epoch_id": sample["epoch_label"],
                "expected_version": ptr.epoch_version,
            },
        )

    def tearDown(self) -> None:
        self.app.close()
        self._tmp.cleanup()

    def test_routes_manifest_exposes_credential_routes(self) -> None:
        _, routes = self.app.dispatch("GET", "/routes")
        paths = {r["path"] for r in routes["routes"]}
        self.assertIn("/api/lehr/credential", paths)
        self.assertIn("/api/lehr/credential/adjudicate", paths)
        self.assertGreaterEqual(len(routes["routes"]), 10)

    def test_search_with_query_order_issues_version_pinned_credential(self) -> None:
        payload = {**self.sample["search_query"], "query_order_id": "QO-SAMPLE-001"}
        status, body = self.app.dispatch("POST", "/api/lehr/search", payload)
        self.assertEqual(status, 200)
        cred = body["credential"]
        self.assertEqual(cred["query_order_id"], "QO-SAMPLE-001")
        self.assertTrue(cred["credential_id"].startswith("CCR-"))
        self.assertFalse(cred["replayed"])
        # Pin matches the active switched pointer exactly.
        self.assertEqual(cred["epoch_id"], self.switch_res["pointer"]["active_epoch_id"])
        self.assertEqual(cred["epoch_version"], self.switch_res["pointer"]["epoch_version"])
        self.assertEqual(cred["config_hash"], self.switch_res["pointer"]["config_hash"])
        self.assertEqual(cred["seek_status"], "OK")
        self.assertGreaterEqual(cred["candidate_count"], 1)

        # Credential scores are the same single execution as the search response.
        seek_by_id = {c["slot_id"]: c for c in body["seek"]["candidates"]}
        cal_by_id = {c["slot_id"]: c for c in body["calibration_rank"]["ranked_candidates"]}
        for cc in cred["candidates"]:
            self.assertEqual(cc["rrf_score"], round(seek_by_id[cc["slot_id"]]["rrf_score"], 8))
            self.assertEqual(
                cc["calibration_score"],
                round(cal_by_id[cc["slot_id"]]["final_rank_score"], 9),
            )
            self.assertEqual(cc["zone"], "B")

        # Persisted and queryable through the service.
        stored = self.app.credential_service.get_credential(KILN_ID, query_order_id="QO-SAMPLE-001")
        self.assertEqual(stored.credential_id, cred["credential_id"])
        self.assertEqual(stored.version_tuple, (
            self.switch_res["pointer"]["active_epoch_id"],
            self.switch_res["pointer"]["epoch_version"],
            self.switch_res["pointer"]["config_hash"],
        ))

    def test_same_query_order_retry_returns_same_credential_without_duplicate(self) -> None:
        payload = {**self.sample["search_query"], "query_order_id": "QO-IDEM-001"}
        _, first = self.app.dispatch("POST", "/api/lehr/search", payload)
        first_id = first["credential"]["credential_id"]

        # Retry through the HTTP surface with the identical query order.
        status, second = self.app.dispatch("POST", "/api/lehr/search", payload)
        self.assertEqual(status, 200)
        self.assertEqual(second["credential"]["credential_id"], first_id)
        self.assertTrue(second["credential"]["replayed"])

        # Direct service retry is idempotent as well.
        query = KilnSeekQuery(
            KILN_ID, "B", 5.0, 2440, 3.5, (510.0, 495.0, 480.0, 466.0), top_k=5
        )
        outcome = self.app.credential_service.issue_or_get(
            kiln_id=KILN_ID, query=query, query_order_id="QO-IDEM-001"
        )
        self.assertTrue(outcome.replayed)
        self.assertEqual(outcome.credential.credential_id, first_id)

        rows = self.app.store.list_candidate_credentials(KILN_ID)
        self.assertEqual(len([r for r in rows if r["query_order_id"] == "QO-IDEM-001"]), 1)

    def test_same_order_with_different_query_is_conflict(self) -> None:
        payload = {**self.sample["search_query"], "query_order_id": "QO-CONFLICT"}
        self.app.dispatch("POST", "/api/lehr/search", payload)
        changed = {
            **self.sample["search_query"],
            "thickness_mm": 8.0,
            "width_mm": 3300,
            "query_order_id": "QO-CONFLICT",
        }
        status, err = self.app.dispatch("POST", "/api/lehr/search", changed)
        self.assertEqual(status, 409)
        self.assertEqual(err["error_code"], "ERR_QUERY_ORDER_CONFLICT")

    def test_credential_issue_endpoint_requires_query_order(self) -> None:
        status, err = self.app.dispatch("POST", "/api/lehr/credential", self.sample["search_query"])
        self.assertEqual(status, 400)
        self.assertEqual(err["error_code"], "ERR_MISSING_QUERY_ORDER_ID")

        payload = {**self.sample["search_query"], "query_order_id": "QO_DIRECT"}
        status, body = self.app.dispatch("POST", "/api/lehr/credential/issue", payload)
        self.assertEqual(status, 200)
        self.assertEqual(body["credential"]["query_order_id"], "QO_DIRECT")
        self.assertIn("seek", body)

    def test_candidate_voucher_aliases_are_wired(self) -> None:
        from anneal_kiln_index import candidate_voucher as cv_mod

        self.assertIs(cv_mod.CandidateVoucherService, CandidateCredentialService)
        self.assertIs(self.app.candidate_voucher_service, self.app.credential_service)
        payload = {**self.sample["search_query"], "query_order_id": "QO-ALIAS"}
        status, body = self.app.dispatch("POST", "/api/lehr/candidate-voucher", payload)
        self.assertEqual(status, 200)
        self.assertEqual(body["candidate_voucher"]["credential_id"],
                         body["credential"]["credential_id"])
        self.assertEqual(body["credential"]["voucher_id"], body["credential"]["credential_id"])

        status, adj = self.app.dispatch(
            "POST",
            "/api/lehr/candidate-voucher/adjudicate",
            {"kiln_id": KILN_ID, "query_order_id": "QO-ALIAS"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(adj["adjudication"]["verdict"], "REUSABLE_AS_IS")

        status, listing = self.app.dispatch(
            "GET", f"/api/lehr/candidate-voucher?kiln_id={KILN_ID}"
        )
        self.assertEqual(status, 200)
        self.assertGreaterEqual(listing["credential_count"], 1)

    def test_adjudicate_reusable_as_is_and_ledger_query(self) -> None:
        payload = {**self.sample["search_query"], "query_order_id": "QO-ADJUST-OK"}
        _, search = self.app.dispatch("POST", "/api/lehr/search", payload)
        cred_id = search["credential"]["credential_id"]

        status, adj_body = self.app.dispatch(
            "POST",
            "/api/lehr/credential/adjudicate",
            {"kiln_id": KILN_ID, "query_order_id": "QO-ADJUST-OK"},
        )
        self.assertEqual(status, 200)
        adj = adj_body["adjudication"]
        self.assertEqual(adj["credential_id"], cred_id)
        self.assertEqual(adj["verdict"], CredentialVerdict.REUSABLE_AS_IS.value)
        self.assertEqual(adj["reuse_scope"], ReuseScope.CURRENT_SHIFT_DIRECT.value)
        self.assertIn("CREDENTIAL_CALIBRATION_SCORES_STABLE", adj["rule_codes"])
        frozen_ids = [c["slot_id"] for c in search["credential"]["candidates"]]
        self.assertEqual(
            [u["slot_id"] for u in adj["basis"]["usable_candidates"]],
            frozen_ids,
        )
        for usable in adj["basis"]["usable_candidates"]:
            self.assertEqual(usable["score_source"], "FROZEN")
            self.assertFalse(usable["score_drifted"])

        # Dedicated GET query returns credential + adjudication history.
        status, detail = self.app.dispatch(
            "GET", f"/api/lehr/credential?kiln_id={KILN_ID}&query_order_id=QO-ADJUST-OK"
        )
        self.assertEqual(status, 200)
        self.assertEqual(detail["credential"]["credential_id"], cred_id)
        self.assertEqual(detail["adjudication_count"], 1)
        self.assertEqual(detail["latest_adjudication"]["verdict"], "REUSABLE_AS_IS")

        # Unknown credential is a structured 404.
        status, err = self.app.dispatch(
            "GET", f"/api/lehr/credential?kiln_id={KILN_ID}&query_order_id=NO-SUCH-ORDER"
        )
        self.assertEqual(status, 404)
        self.assertEqual(err["error_code"], "ERR_CREDENTIAL_NOT_FOUND")
        with self.assertRaises(CredentialNotFoundError):
            self.app.credential_service.get_credential(KILN_ID, query_order_id="NO-SUCH-ORDER")

    def test_journal_view_and_atomic_export_contain_credential_and_basis(self) -> None:
        payload = {**self.sample["search_query"], "query_order_id": "QO-LEDGER"}
        self.app.dispatch("POST", "/api/lehr/search", payload)
        self.app.dispatch(
            "POST",
            "/api/lehr/credential/adjudicate",
            {"kiln_id": KILN_ID, "query_order_id": "QO-LEDGER"},
        )
        status, journal = self.app.dispatch(
            "GET", f"/api/lehr/journal?kiln_id={KILN_ID}&export=true"
        )
        self.assertEqual(status, 200)
        self.assertEqual(journal["candidate_credential_count"], 1)
        self.assertEqual(journal["credential_adjudication_count"], 1)
        self.assertEqual(journal["candidate_credentials"][0]["query_order_id"], "QO-LEDGER")
        self.assertEqual(
            journal["credential_adjudications"][0]["verdict"], "REUSABLE_AS_IS"
        )
        # The legacy voucher ledger also carries the new voucher types.
        types = {v["voucher_type"] for v in journal["vouchers"]}
        self.assertIn("EPOCH_VIEW", types)
        self.assertIn("CANDIDATE_CREDENTIAL", types)
        self.assertIn("CREDENTIAL_ADJUDICATION", types)

        export_path = Path(journal["export"]["exported_path"])
        self.assertTrue(export_path.is_file())
        bundle = json.loads(export_path.read_text(encoding="utf-8"))
        self.assertEqual(bundle["candidate_credentials"][0]["query_order_id"], "QO-LEDGER")
        self.assertEqual(bundle["credential_adjudications"][0]["rule_codes"][0] != "", True)
        voucher_types = {v["voucher_type"] for v in bundle["vouchers"]}
        self.assertIn("CANDIDATE_CREDENTIAL", voucher_types)

    def test_switch_and_rollback_after_issuance_make_credential_audit_only(self) -> None:
        payload = {**self.sample["search_query"], "query_order_id": "QO-VERSION"}
        _, search = self.app.dispatch("POST", "/api/lehr/search", payload)
        cred_id = search["credential"]["credential_id"]
        pinned_version = search["credential"]["epoch_version"]

        # A second switch moves the pointer to a new version.
        _, sw2 = self.app.dispatch(
            "POST",
            "/api/lehr/epoch/switch",
            {
                "kiln_id": KILN_ID,
                "target_epoch_id": "epoch-live-2",
                "expected_version": self.switch_res["pointer"]["epoch_version"],
            },
        )
        self.assertEqual(sw2["pointer"]["epoch_version"], pinned_version + 1)

        status, adj_body = self.app.dispatch(
            "POST",
            "/api/lehr/credential/adjudicate",
            {"kiln_id": KILN_ID, "query_order_id": "QO-VERSION"},
        )
        self.assertEqual(status, 200)
        adj = adj_body["adjudication"]
        self.assertEqual(adj["verdict"], CredentialVerdict.VERSION_SUPERSEDED.value)
        self.assertEqual(adj["reuse_scope"], ReuseScope.AUDIT_PINNED_VERSION_ONLY.value)
        self.assertFalse(adj["basis"]["version_check"]["match"])
        self.assertEqual(adj["basis"]["usable_candidates"], [])
        self.assertIn("CREDENTIAL_VERSION_SUPERSEDED", adj["rule_codes"])
        self.assertEqual(adj["credential_id"], cred_id)

        # Rollback to the previous epoch still advances the pointer revision: the pinned
        # full version tuple no longer matches, so the ruling stays audit-only.
        _, rb = self.app.dispatch(
            "POST",
            "/api/lehr/epoch/rollback",
            {
                "kiln_id": KILN_ID,
                "expected_version": sw2["pointer"]["epoch_version"],
                "rollback_reason": "SHATTER_EMERGENCY_ROLLBACK",
            },
        )
        self.assertEqual(rb["pointer"]["active_epoch_id"], self.sample["epoch_label"])
        status, adj2_body = self.app.dispatch(
            "POST",
            "/api/lehr/credential/adjudicate",
            {"kiln_id": KILN_ID, "credential_id": cred_id},
        )
        self.assertEqual(status, 200)
        self.assertEqual(adj2_body["adjudication"]["verdict"],
                         CredentialVerdict.VERSION_SUPERSEDED.value)
        self.assertNotEqual(
            adj2_body["adjudication"]["current_pointer"]["epoch_version"], pinned_version
        )


class TestAdjudicationDriftAndRaceGuards(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmpdir = Path(self._tmp.name)
        self.app = AnnealKilnApp(
            db_path=self.tmpdir / "drift.sqlite3",
            journal_dir=self.tmpdir / "journals",
        )
        self.app.dispatch(
            "POST", "/api/lehr/delta", {"kiln_id": KILN_ID, "deltas": _three_slot_schedule()}
        )
        ptr = self.app.epoch_ctl.get_or_init_pointer(KILN_ID)
        self.ptr = ptr
        self.app.epoch_ctl.switch_epoch(KILN_ID, "epoch-drift", expected_version=ptr.epoch_version)
        self.query = KilnSeekQuery(
            KILN_ID, "B", 5.0, 2440, 3.5, (510.0, 495.0, 480.0, 466.0), top_k=5
        )

    def tearDown(self) -> None:
        self.app.close()
        self._tmp.cleanup()

    def _issue(self, order_id: str = "QO-DRIFT"):
        return self.app.credential_service.issue_or_get(
            kiln_id=KILN_ID, query=self.query, query_order_id=order_id
        )

    def test_pre_effective_aborted_slot_never_enters_credential(self) -> None:
        self.app.tombstone_service.record_aborts(KILN_ID, [_abort("B2", 902)])
        outcome = self._issue("QO-PREABORT")
        ids = outcome.credential.candidate_ids()
        self.assertNotIn("B2", ids)
        self.assertIn("B1", ids)
        self.assertIn("B3", ids)
        fence = self.app.tombstone_service.load_fence(KILN_ID)
        seq_by_id = {s.slot_id: s.seq for s in self.app.epoch_ctl.compile_active_view(KILN_ID).slots}
        for cand in outcome.credential.candidates:
            self.assertFalse(fence.is_revoked(cand.slot_id, seq_by_id[cand.slot_id]))

    def test_adjudication_strikes_revoked_candidate_and_reconciles_score_drift(self) -> None:
        outcome = self._issue("QO-DRIFT")
        cred = outcome.credential
        self.assertEqual(cred.candidate_ids(), ("B3", "B2", "B1"))
        frozen_b1 = next(c for c in cred.candidates if c.slot_id == "B1")
        self.assertAlmostEqual(frozen_b1.calibration_score, 0.399268517, places=8)

        # Same-zone shatter after the search: B2 is revoked and removing it shifts B1's ranks
        # and therefore its calibration score (B3 stays rank 1 and unchanged).
        self.app.tombstone_service.record_aborts(KILN_ID, [_abort("B2", 902)])
        adj = self.app.credential_service.adjudicate(
            kiln_id=KILN_ID, query_order_id="QO-DRIFT"
        )

        self.assertEqual(adj.verdict, CredentialVerdict.PARTIALLY_REUSABLE.value)
        self.assertEqual(adj.reuse_scope, ReuseScope.CURRENT_SHIFT_SURVIVORS_ONLY.value)
        self.assertEqual(adj.basis["struck_candidate_ids"], ["B2"])
        self.assertIn("CREDENTIAL_CANDIDATE_REVOKED_AFTER_ISSUE", adj.rule_codes)
        self.assertIn("CREDENTIAL_CALIBRATION_SCORES_DRIFT", adj.rule_codes)

        recon = {r["slot_id"]: r for r in adj.basis["score_reconciliation"]}
        self.assertTrue(recon["B1"]["score_drifted"])
        self.assertGreater(abs(recon["B1"]["calibration_score_delta"]), 1e-9)
        self.assertAlmostEqual(recon["B1"]["current_calibration_score"], 0.399732576, places=8)
        self.assertFalse(recon["B3"]["score_drifted"])

        usable = {u["slot_id"]: u for u in adj.basis["usable_candidates"]}
        self.assertEqual(set(usable), {"B1", "B3"})
        self.assertEqual(usable["B1"]["score_source"], "RECOMPUTED_CURRENT_POOL")
        self.assertAlmostEqual(
            usable["B1"]["effective_calibration_score"],
            recon["B1"]["current_calibration_score"],
            places=12,
        )
        self.assertEqual(usable["B3"]["score_source"], "FROZEN")

        # The frozen credential itself is immutable: B1's issued score is untouched.
        reloaded = self.app.credential_service.get_credential(KILN_ID, query_order_id="QO-DRIFT")
        reloaded_b1 = next(c for c in reloaded.candidates if c.slot_id == "B1")
        self.assertAlmostEqual(reloaded_b1.calibration_score, frozen_b1.calibration_score, places=12)

        # The live re-search indeed no longer returns B2.
        _, live = self.app.dispatch("POST", "/api/lehr/search", {**B_QUERY})
        live_ids = {c["slot_id"] for c in live["seek"]["candidates"]}
        self.assertNotIn("B2", live_ids)
        self.assertIn("B1", live_ids)

    def test_retry_of_same_order_after_abort_keeps_original_credential_frozen(self) -> None:
        first = self._issue("QO-RETRY-LIVE")
        first_id = first.credential.credential_id
        self.app.tombstone_service.record_aborts(KILN_ID, [_abort("B1", 901)])

        # HTTP retry with the same query order must not open a second credential; the
        # response's live search reflects the abort while the credential stays frozen.
        status, body = self.app.dispatch(
            "POST", "/api/lehr/search", {**B_QUERY, "query_order_id": "QO-RETRY-LIVE"}
        )
        self.assertEqual(status, 200)
        self.assertEqual(body["credential"]["credential_id"], first_id)
        self.assertTrue(body["credential"]["replayed"])
        frozen_ids = [c["slot_id"] for c in body["credential"]["candidates"]]
        self.assertIn("B1", frozen_ids)  # frozen at issuance
        live_ids = {c["slot_id"] for c in body["seek"]["candidates"]}
        self.assertNotIn("B1", live_ids)  # live response sees the effective abort
        self.assertEqual(
            len([r for r in self.app.store.list_candidate_credentials(KILN_ID)
                 if r["query_order_id"] == "QO-RETRY-LIVE"]),
            1,
        )

        adj = self.app.credential_service.adjudicate(
            kiln_id=KILN_ID, query_order_id="QO-RETRY-LIVE"
        )
        self.assertEqual(adj.verdict, CredentialVerdict.PARTIALLY_REUSABLE.value)
        self.assertEqual(adj.basis["struck_candidate_ids"], ["B1"])

    def test_commit_transaction_revalidates_epoch_and_fence(self) -> None:
        now = "2026-12-07T08:00:00+00:00"
        base_payload = {
            "credential_id": "CCR-TXGUARD0001",
            "kiln_id": KILN_ID,
            "query_order_id": "QO-TX-GUARD",
            "epoch_id": "epoch-drift",
            "epoch_version": self.ptr.epoch_version + 1,  # switch bumped v1 -> v2
            "config_hash": self.app.cache.active_config_hash,
            "snapshot_digest": "snap-digest",
            "query_digest": "query-digest",
            "strict_band_only": False,
            "query": {"zone": "B"},
            "seek_status": "OK",
            "candidate_count": 1,
            "candidates": [{"slot_id": "B1"}],
            "candidate_digest": "cand-digest",
            "issuance_guard": {},
            "issued_at_utc": now,
            "candidate_checks": [("B1", 1)],
        }
        inserted, row = self.app.store.insert_candidate_credential_if_absent(dict(base_payload))
        self.assertTrue(inserted)
        self.assertIsNotNone(row)
        # Same order retried at the store layer is idempotent.
        inserted_again, existing = self.app.store.insert_candidate_credential_if_absent(dict(base_payload))
        self.assertFalse(inserted_again)
        self.assertEqual(existing["credential_id"], base_payload["credential_id"])

        # An abort committed before the commit transaction invalidates the candidate check.
        self.app.tombstone_service.record_aborts(KILN_ID, [_abort("B1", 901)])
        race_payload = {**base_payload, "credential_id": "CCR-TXGUARD0002",
                        "query_order_id": "QO-TX-RACE-FENCE"}
        with self.assertRaises(CredentialIssuanceRaceError) as ctx:
            self.app.store.insert_candidate_credential_if_absent(race_payload)
        self.assertEqual(ctx.exception.reason, "CANDIDATE_REVOKED")
        self.assertIsNone(
            self.app.store.get_candidate_credential(KILN_ID, query_order_id="QO-TX-RACE-FENCE")
        )

        # A pointer switch after scoring invalidates the pinned version check.
        current = self.app.epoch_ctl.get_or_init_pointer(KILN_ID)
        self.app.epoch_ctl.switch_epoch(
            KILN_ID, "epoch-tx-race", expected_version=current.epoch_version
        )
        epoch_race_payload = {
            **base_payload,
            "credential_id": "CCR-TXGUARD0003",
            "query_order_id": "QO-TX-RACE-EPOCH",
            "epoch_id": "epoch-drift",
            "epoch_version": self.ptr.epoch_version + 1,
        }
        with self.assertRaises(CredentialIssuanceRaceError) as ctx2:
            self.app.store.insert_candidate_credential_if_absent(epoch_race_payload)
        self.assertEqual(ctx2.exception.reason, "EPOCH_CHANGED")
        self.assertIsNone(
            self.app.store.get_candidate_credential(KILN_ID, query_order_id="QO-TX-RACE-EPOCH")
        )

    def test_service_retries_on_commit_fence_race_and_excludes_aborted_slot(self) -> None:
        svc: CandidateCredentialService = self.app.credential_service
        real_insert = self.app.store.insert_candidate_credential_if_absent
        calls = {"n": 0}

        def flaky_insert(payload):
            calls["n"] += 1
            if calls["n"] == 1:
                # Simulate a concurrent abort committing in the window after scoring and
                # before the credential commit transaction.
                self.app.tombstone_service.record_aborts(KILN_ID, [_abort("B2", 902)])
            return real_insert(payload)

        with mock.patch.object(
            self.app.store,
            "insert_candidate_credential_if_absent",
            side_effect=flaky_insert,
        ):
            outcome = svc.issue_or_get(kiln_id=KILN_ID, query=self.query,
                                       query_order_id="QO-RACE-RETRY-FENCE")

        self.assertFalse(outcome.replayed)
        self.assertEqual(calls["n"], 2)
        self.assertGreaterEqual(outcome.credential.issuance_guard["race_attempt"], 2)
        self.assertNotIn("B2", outcome.credential.candidate_ids())
        self.assertEqual(outcome.execution.epoch_id, "epoch-drift")
        # The persisted row is the retried, clean credential.
        stored = svc.get_credential(KILN_ID, query_order_id="QO-RACE-RETRY-FENCE")
        self.assertEqual(stored.credential_id, outcome.credential.credential_id)
        self.assertNotIn("B2", stored.candidate_ids())

    def test_service_retries_on_commit_epoch_race_and_pins_new_version(self) -> None:
        svc = self.app.credential_service
        real_insert = self.app.store.insert_candidate_credential_if_absent
        calls = {"n": 0}

        def flaky_insert(payload):
            calls["n"] += 1
            if calls["n"] == 1:
                current = self.app.epoch_ctl.get_or_init_pointer(KILN_ID)
                self.app.epoch_ctl.switch_epoch(
                    KILN_ID, "epoch-collision-winner",
                    expected_version=current.epoch_version,
                    operator_id="RACE_TEST",
                )
            return real_insert(payload)

        with mock.patch.object(
            self.app.store,
            "insert_candidate_credential_if_absent",
            side_effect=flaky_insert,
        ):
            outcome = svc.issue_or_get(kiln_id=KILN_ID, query=self.query,
                                       query_order_id="QO-RACE-RETRY-EPOCH")

        self.assertEqual(calls["n"], 2)
        self.assertFalse(outcome.replayed)
        cred = outcome.credential
        self.assertEqual(cred.epoch_id, "epoch-collision-winner")
        current = self.app.epoch_ctl.get_or_init_pointer(KILN_ID)
        self.assertEqual(
            cred.version_tuple,
            (current.active_epoch_id, int(current.epoch_version), current.config_hash),
        )
        # Candidates and scores come from the retried pipeline on the new version.
        self.assertEqual(outcome.execution.epoch_id, cred.epoch_id)
        self.assertEqual(outcome.execution.epoch_version, cred.epoch_version)
        self.assertEqual(outcome.execution.config_hash, cred.config_hash)


class TestCandidateCredentialConcurrency(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmpdir = Path(self._tmp.name)
        self.app = AnnealKilnApp(
            db_path=self.tmpdir / "conc.sqlite3",
            journal_dir=self.tmpdir / "journals",
        )
        slots = [_b_slot(i, f"B{i:02d}", exposure_rank=(i % 9) + 1,
                        profile=(510.0 - i, 495.0 - i, 480.0 - i, 466.0 - i))
                 for i in range(1, 13)]
        self.app.dispatch("POST", "/api/lehr/delta", {"kiln_id": KILN_ID, "deltas": slots})
        ptr = self.app.epoch_ctl.get_or_init_pointer(KILN_ID)
        self.app.epoch_ctl.switch_epoch(KILN_ID, "epoch-conc", expected_version=ptr.epoch_version)
        self.query = KilnSeekQuery(
            KILN_ID, "B", 5.0, 2440, 3.5, (510.0, 495.0, 480.0, 466.0), top_k=5
        )

    def tearDown(self) -> None:
        self.app.close()
        self._tmp.cleanup()

    def test_same_order_concurrent_retry_storm_creates_one_credential(self) -> None:
        barrier = threading.Barrier(12)
        results: list[tuple[int, dict]] = []
        errors: list[BaseException] = []
        lock = threading.Lock()

        def worker() -> None:
            try:
                barrier.wait(timeout=5)
                status, body = self.app.dispatch(
                    "POST", "/api/lehr/search", {**B_QUERY, "query_order_id": "QO-STORM"}
                )
                with lock:
                    results.append((status, body))
            except BaseException as exc:  # noqa: BLE001 - surface in assertion
                with lock:
                    errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 12)
        self.assertTrue(all(status == 200 for status, _ in results))
        ids = {body["credential"]["credential_id"] for _, body in results}
        self.assertEqual(len(ids), 1)
        replay_flags = [body["credential"]["replayed"] for _, body in results]
        self.assertIn(False, replay_flags)
        self.assertEqual(
            len([r for r in self.app.store.list_candidate_credentials(KILN_ID)
                 if r["query_order_id"] == "QO-STORM"]),
            1,
        )

    def test_concurrent_distinct_orders_and_aborts_preserve_ledger_invariants(self) -> None:
        outcomes: list = []
        errors: list[BaseException] = []
        results_lock = threading.Lock()

        def issuer(index: int) -> None:
            try:
                outcome = self.app.credential_service.issue_or_get(
                    kiln_id=KILN_ID,
                    query=self.query,
                    query_order_id=f"QO-CHAOS-{index:02d}",
                )
                with results_lock:
                    outcomes.append(outcome)
            except BaseException as exc:  # noqa: BLE001
                with results_lock:
                    errors.append(exc)

        def abort_worker(start: int) -> None:
            try:
                aborts = [_abort(f"B{start + i:02d}", 1000 + start + i) for i in range(3)]
                self.app.tombstone_service.record_aborts(KILN_ID, aborts)
            except BaseException as exc:  # noqa: BLE001
                with results_lock:
                    errors.append(exc)

        threads = [threading.Thread(target=issuer, args=(i,)) for i in range(6)]
        threads += [threading.Thread(target=abort_worker, args=(1,)),
                    threading.Thread(target=abort_worker, args=(7,))]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=20)

        self.assertEqual(errors, [])
        self.assertEqual(len(outcomes), 6)
        valid_verdicts = {v.value for v in CredentialVerdict}
        for outcome in outcomes:
            cred = outcome.credential
            ids = cred.candidate_ids()
            self.assertEqual(len(ids), len(set(ids)))
            # Every credential can be adjudicated against the current ledger state.
            adj = self.app.credential_service.adjudicate(
                kiln_id=KILN_ID, credential_id=cred.credential_id
            )
            self.assertIn(adj.verdict, valid_verdicts)
            self.assertTrue(adj.rule_codes)
            self.assertIn("rule_evidence", adj.basis)
            # Reload round-trip preserves the frozen snapshot.
            reloaded = self.app.credential_service.get_credential(
                KILN_ID, credential_id=cred.credential_id
            )
            self.assertEqual(reloaded.credential_id, cred.credential_id)
            self.assertEqual([c.to_storage_dict() for c in reloaded.candidates],
                             [c.to_storage_dict() for c in cred.candidates])

        # All six credentials plus six adjudications are visible in the ledger tables.
        self.assertEqual(len(self.app.credential_service.list_credentials(KILN_ID)), 6)
        self.assertEqual(
            len(self.app.credential_service.list_adjudications(KILN_ID)), 6
        )


class TestCandidateCredentialPersistence(unittest.TestCase):
    def test_credential_and_adjudication_reload_after_store_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "reload.sqlite3"
            journal_dir = Path(tmpdir) / "journals"
            app = AnnealKilnApp(db_path=db_path, journal_dir=journal_dir)
            try:
                sample = json.loads(
                    (SAMPLE_DIR / "float_ribbon_schedule.json").read_text(encoding="utf-8")
                )
                app.dispatch("POST", "/api/lehr/delta",
                             {"kiln_id": KILN_ID, "deltas": sample["deltas"]})
                ptr = app.epoch_ctl.get_or_init_pointer(KILN_ID)
                app.dispatch("POST", "/api/lehr/epoch/switch", {
                    "kiln_id": KILN_ID,
                    "target_epoch_id": sample["epoch_label"],
                    "expected_version": ptr.epoch_version,
                })
                app.dispatch("POST", "/api/lehr/search",
                             {**sample["search_query"], "query_order_id": "QO-RELOAD"})
                app.credential_service.adjudicate(kiln_id=KILN_ID, query_order_id="QO-RELOAD")
            finally:
                app.close()

            app2 = AnnealKilnApp(db_path=db_path, journal_dir=journal_dir)
            try:
                detail = app2.credential_service.get_credential_detail(
                    KILN_ID, query_order_id="QO-RELOAD"
                )
                self.assertEqual(detail["credential"]["query_order_id"], "QO-RELOAD")
                self.assertEqual(detail["adjudication_count"], 1)
                self.assertEqual(detail["latest_adjudication"]["verdict"], "REUSABLE_AS_IS")
                pointer = app2.store.get_epoch(KILN_ID)
                journal_view = app2.journal_service.get_journal_view(
                    KILN_ID, pointer["active_epoch_id"], pointer["config_hash"]
                )
                self.assertEqual(journal_view["candidate_credential_count"], 1)
                self.assertEqual(journal_view["credential_adjudication_count"], 1)
                voucher_types = {v["voucher_type"] for v in journal_view["vouchers"]}
                self.assertIn("CANDIDATE_CREDENTIAL", voucher_types)
                self.assertIn("CREDENTIAL_ADJUDICATION", voucher_types)
            finally:
                app2.close()

    def test_empty_pool_query_still_issues_idempotent_not_reusable_credential(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            app = AnnealKilnApp(
                db_path=Path(tmpdir) / "empty.sqlite3",
                journal_dir=Path(tmpdir) / "j",
            )
            try:
                sample = json.loads(
                    (SAMPLE_DIR / "float_ribbon_schedule.json").read_text(encoding="utf-8")
                )
                app.dispatch("POST", "/api/lehr/delta",
                             {"kiln_id": KILN_ID, "deltas": sample["deltas"]})
                ptr = app.epoch_ctl.get_or_init_pointer(KILN_ID)
                app.dispatch("POST", "/api/lehr/epoch/switch", {
                    "kiln_id": KILN_ID,
                    "target_epoch_id": sample["epoch_label"],
                    "expected_version": ptr.epoch_version,
                })
                app.dispatch("POST", "/api/lehr/abort", {"kiln_id": KILN_ID, "aborts": [{
                    "tombstone_seq": 301,
                    "slot_id": "SLOT-B-0104",
                    "kiln_id": KILN_ID,
                    "zone": "B",
                    "reason_code": "SHATTER_THERMAL_SHOCK",
                    "cullet_tonnage": "156.750",
                    "abort_utc": "2026-12-06T09:20:00Z",
                    "operator_id": "OP_EDGE",
                }]})
                empty_query = {
                    **sample["search_query"],
                    "strict_band_only": True,
                    "query_order_id": "QO-EMPTY",
                }
                status, body = app.dispatch("POST", "/api/lehr/search", empty_query)
                self.assertEqual(status, 200)
                self.assertEqual(body["credential"]["candidate_count"], 0)
                first_id = body["credential"]["credential_id"]

                _, retry = app.dispatch("POST", "/api/lehr/search", empty_query)
                self.assertEqual(retry["credential"]["credential_id"], first_id)
                self.assertTrue(retry["credential"]["replayed"])

                adj = app.credential_service.adjudicate(
                    kiln_id=KILN_ID, query_order_id="QO-EMPTY"
                )
                self.assertEqual(adj.verdict, CredentialVerdict.NOT_REUSABLE.value)
                self.assertEqual(adj.reuse_scope, ReuseScope.NONE.value)
                self.assertIn("CREDENTIAL_NO_CANDIDATES_AT_ISSUANCE", adj.rule_codes)
            finally:
                app.close()


if __name__ == "__main__":
    unittest.main()
