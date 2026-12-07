"""Unit tests for shatter_tombstone revocation fences and tonnage conservation."""

from decimal import Decimal
import tempfile
import unittest
from pathlib import Path

from anneal_kiln_index.core import InvalidPayloadError, LehrWalStore
from anneal_kiln_index.ribbon_delta_in import RibbonDeltaService
from anneal_kiln_index.shatter_tombstone import ShatterTombstoneService


def _abort_row(seq: int, slot_id: str, reason: str = "SHATTER_THERMAL_SHOCK", tonnage: str = "150.000"):
    return {
        "tombstone_seq": seq,
        "slot_id": slot_id,
        "kiln_id": "LINE_FLOAT_01",
        "zone": "A",
        "reason_code": reason,
        "cullet_tonnage": tonnage,
        "abort_utc": "2026-12-06T06:30:00Z",
        "operator_id": "OP_07",
    }


def _slot_row(seq: int, slot_id: str, tonnage: str = "150.000", op: str = "UPSERT"):
    return {
        "seq": seq,
        "slot_id": slot_id,
        "kiln_id": "LINE_FLOAT_01",
        "zone": "A",
        "thickness_mm": 6.0,
        "width_mm": 3300,
        "ramp_c_per_min": 4.0,
        "target_temp_c": 580.0,
        "tonnage": tonnage,
        "window_start": "2026-12-06T04:00:00Z",
        "window_end": "2026-12-06T08:00:00Z",
        "exposure_rank": 2,
        "thermal_profile": [580.0, 560.0],
        "sensor_series": [4.5, 4.7],
        "residual_stress_mpa": 4.6,
        "edge_bow_mm": 0.29,
        "op": op,
    }


class TestShatterTombstone(unittest.TestCase):
    def test_record_aborts_and_build_revocation_fence(self) -> None:
        svc = ShatterTombstoneService()
        res = svc.record_aborts(
            "LINE_FLOAT_01",
            [
                _abort_row(201, "SLOT-A-01"),
                _abort_row(202, "SLOT-B-02", reason="ROLLER_JAM_EDGE_CRACK", tonnage="200.000"),
            ],
        )
        self.assertEqual(res["recorded_count"], 2)
        fence = svc.load_fence("LINE_FLOAT_01")
        self.assertTrue(fence.is_revoked("SLOT-A-01", 150))
        self.assertTrue(fence.is_revoked("SLOT-A-01", 201))
        self.assertFalse(fence.is_revoked("SLOT-A-01", 205))

    def test_fence_blocks_stale_resurrection_and_permits_newer_reissue(self) -> None:
        delta_svc = RibbonDeltaService()
        tomb_svc = ShatterTombstoneService()
        tomb_svc.record_aborts("LINE_FLOAT_01", [_abort_row(100, "SLOT-A-01")])
        report = delta_svc.ingest_batch(
            "LINE_FLOAT_01",
            [
                _slot_row(95, "SLOT-A-01"),
                _slot_row(101, "SLOT-A-02"),
            ],
        )
        surviving, blocked = tomb_svc.apply_fence("LINE_FLOAT_01", report.accepted_slots)
        self.assertEqual([s.slot_id for s in surviving], ["SLOT-A-02"])
        self.assertEqual([b.slot_id for b in blocked], ["SLOT-A-01"])

        reissued = delta_svc.ingest_batch("LINE_FLOAT_01", [_slot_row(105, "SLOT-A-01")])
        surviving2, blocked2 = tomb_svc.apply_fence("LINE_FLOAT_01", reissued.accepted_slots)
        self.assertEqual([s.slot_id for s in surviving2], ["SLOT-A-01"])
        self.assertEqual(blocked2, [])

    def test_tonnage_conservation_across_active_and_tombstoned_slots(self) -> None:
        delta_svc = RibbonDeltaService()
        tomb_svc = ShatterTombstoneService()
        tomb_svc.record_aborts("LINE_FLOAT_01", [_abort_row(120, "SLOT-A-01", tonnage="142.125")])
        report = delta_svc.ingest_batch(
            "LINE_FLOAT_01",
            [
                _slot_row(110, "SLOT-A-01", tonnage="142.125"),
                _slot_row(111, "SLOT-A-02", tonnage="257.875"),
            ],
        )
        summary = tomb_svc.reconcile_tonnage("LINE_FLOAT_01", report.accepted_slots)
        self.assertEqual(summary.total_scheduled_tonnage, Decimal("400.000"))
        self.assertEqual(summary.active_tonnage, Decimal("257.875"))
        self.assertEqual(summary.tombstoned_tonnage, Decimal("142.125"))
        self.assertEqual(summary.to_dict()["conservation_delta"], "0.000")

    def test_revoke_op_slot_is_blocked_even_without_explicit_tombstone_row(self) -> None:
        delta_svc = RibbonDeltaService()
        tomb_svc = ShatterTombstoneService()
        report = delta_svc.ingest_batch("LINE_FLOAT_01", [_slot_row(10, "SLOT-A-09", op="REVOKE")])
        surviving, blocked = tomb_svc.apply_fence("LINE_FLOAT_01", report.accepted_slots)
        self.assertEqual(surviving, [])
        self.assertEqual(len(blocked), 1)

    def test_invalid_abort_reason_and_naive_utc_rejected(self) -> None:
        tomb_svc = ShatterTombstoneService()
        bad_reason = _abort_row(10, "SLOT-A-01", reason="UNKNOWN_CAUSE")
        with self.assertRaises(InvalidPayloadError):
            tomb_svc.record_aborts("LINE_FLOAT_01", [bad_reason])
        bad_ts = _abort_row(10, "SLOT-A-01")
        bad_ts["abort_utc"] = "2026-12-06T06:30:00"
        with self.assertRaises(InvalidPayloadError):
            tomb_svc.record_aborts("LINE_FLOAT_01", [bad_ts])

    def test_tombstone_persists_across_wal_store_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "tomb.sqlite3"
            store1 = LehrWalStore(db_path)
            svc1 = ShatterTombstoneService(store=store1)
            svc1.record_aborts("LINE_FLOAT_01", [_abort_row(300, "SLOT-X-99")])
            store1.close()

            store2 = LehrWalStore(db_path)
            svc2 = ShatterTombstoneService(store=store2)
            fence = svc2.load_fence("LINE_FLOAT_01")
            store2.close()
            self.assertTrue(fence.is_revoked("SLOT-X-99", 250))


if __name__ == "__main__":
    unittest.main()
