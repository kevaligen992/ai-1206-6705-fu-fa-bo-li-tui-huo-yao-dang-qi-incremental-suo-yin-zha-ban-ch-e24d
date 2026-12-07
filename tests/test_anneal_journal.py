"""Unit tests for anneal_journal vouchers, atomic JSON export, and unwritable path fallback."""

from decimal import Decimal
import json
import tempfile
import unittest
from pathlib import Path

from anneal_kiln_index.anneal_journal import AnnealJournalService, VoucherType
from anneal_kiln_index.core import EpochCacheRegistry, LehrWalStore
from anneal_kiln_index.lehr_zone_seg import LehrZoneSegmentService
from anneal_kiln_index.ribbon_delta_in import RibbonDeltaService
from anneal_kiln_index.shatter_tombstone import ShatterTombstoneService


def _slot_dict(seq: int, slot_id: str, tonnage: str):
    return {
        "seq": seq,
        "slot_id": slot_id,
        "kiln_id": "LINE_FLOAT_01",
        "zone": "A",
        "thickness_mm": 5.0,
        "width_mm": 2440,
        "ramp_c_per_min": 3.8,
        "target_temp_c": 578.0,
        "tonnage": tonnage,
        "window_start": "2026-12-06T08:00:00Z",
        "window_end": "2026-12-06T12:00:00Z",
        "exposure_rank": 1,
        "thermal_profile": [578.0, 560.0],
        "sensor_series": [4.5, 4.7],
        "residual_stress_mpa": 4.6,
        "edge_bow_mm": 0.28,
    }


class TestAnnealJournal(unittest.TestCase):
    def test_record_epoch_view_voucher_and_tonnage_conservation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = LehrWalStore(Path(tmpdir) / "j.sqlite3")
            try:
                cache = EpochCacheRegistry()
                delta_svc = RibbonDeltaService(store=store)
                tomb_svc = ShatterTombstoneService(store=store)
                seg_svc = LehrZoneSegmentService(cache_registry=cache)
                journal_svc = AnnealJournalService(store=store, cache_registry=cache)

                slots = delta_svc.ingest_batch(
                    "LINE_FLOAT_01",
                    [_slot_dict(1, "S1", "100.250"), _slot_dict(2, "S2", "200.750")],
                ).accepted_slots
                tomb_svc.record_aborts(
                    "LINE_FLOAT_01",
                    [
                        {
                            "tombstone_seq": 5,
                            "slot_id": "S1",
                            "kiln_id": "LINE_FLOAT_01",
                            "zone": "A",
                            "reason_code": "SHATTER_THERMAL_SHOCK",
                            "cullet_tonnage": "100.250",
                            "abort_utc": "2026-12-06T09:00:00Z",
                            "operator_id": "OP1",
                        }
                    ],
                )
                fence = tomb_svc.load_fence("LINE_FLOAT_01")
                snap = seg_svc.compile_segment("LINE_FLOAT_01", "epoch-1", "cfg-1", slots, fence)
                summary = tomb_svc.reconcile_tonnage("LINE_FLOAT_01", slots)

                res = journal_svc.record_epoch_view(
                    kiln_id="LINE_FLOAT_01",
                    epoch_id="epoch-1",
                    epoch_version=2,
                    config_hash="cfg-1",
                    snapshot=snap,
                    tombstone_summary=summary,
                )
                v = res["voucher"]
                self.assertEqual(v["voucher_type"], VoucherType.EPOCH_VIEW.value)
                self.assertTrue(v["tonnage_conserved"])
                self.assertEqual(Decimal(v["total_tonnage"]), Decimal("301.000"))
                self.assertEqual(Decimal(v["active_tonnage"]), Decimal("200.750"))
                self.assertEqual(Decimal(v["tombstoned_tonnage"]), Decimal("100.250"))
            finally:
                store.close()

    def test_record_shatter_rollback_voucher(self) -> None:
        journal_svc = AnnealJournalService()
        tomb_svc = ShatterTombstoneService()
        delta_svc = RibbonDeltaService()
        slots = delta_svc.ingest_batch("LINE_FLOAT_01", [_slot_dict(1, "S1", "88.500")]).accepted_slots
        tomb_svc.record_aborts(
            "LINE_FLOAT_01",
            [
                {
                    "tombstone_seq": 9,
                    "slot_id": "S1",
                    "kiln_id": "LINE_FLOAT_01",
                    "zone": "A",
                    "reason_code": "CULLET_DROP_BLOCK",
                    "cullet_tonnage": "88.500",
                    "abort_utc": "2026-12-06T09:30:00Z",
                    "operator_id": "OP3",
                }
            ],
        )
        fence = tomb_svc.load_fence("LINE_FLOAT_01")
        summary = tomb_svc.reconcile_tonnage("LINE_FLOAT_01", slots)
        res = journal_svc.record_shatter_rollback(
            kiln_id="LINE_FLOAT_01",
            epoch_id="epoch-0",
            epoch_version=3,
            config_hash="cfg-rb",
            fence=fence,
            tombstone_summary=summary,
            operator_id="OP3",
            rollback_reason="CULLET_DROP",
        )
        self.assertEqual(res["voucher"]["voucher_type"], VoucherType.SHATTER_ROLLBACK.value)
        self.assertEqual(res["voucher"]["summary"]["revoked_slots"][0]["slot_id"], "S1")

    def test_atomic_json_export_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            export_file = Path(tmpdir) / "nested" / "journal_export.json"
            journal_svc = AnnealJournalService()
            delta_svc = RibbonDeltaService()
            tomb_svc = ShatterTombstoneService()
            seg_svc = LehrZoneSegmentService()

            slots = delta_svc.ingest_batch("LINE_FLOAT_01", [_slot_dict(1, "S1", "50.000")]).accepted_slots
            snap = seg_svc.compile_segment("LINE_FLOAT_01", "ep-a", "cfg-a", slots, tomb_svc.load_fence("LINE_FLOAT_01"))
            summary = tomb_svc.reconcile_tonnage("LINE_FLOAT_01", slots)
            res = journal_svc.record_epoch_view(
                "LINE_FLOAT_01", "ep-a", 2, "cfg-a", snap, summary, export_path=export_file
            )
            self.assertFalse(res["export"]["degraded_export"])
            self.assertTrue(export_file.is_file())
            loaded = json.loads(export_file.read_text(encoding="utf-8"))
            self.assertEqual(loaded["voucher_count"], 1)
            self.assertEqual(loaded["config_hash"], "cfg-a")

    def test_unwritable_parent_blocker_file_triggers_degraded_export_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            # Using a regular file as parent deterministically raises NotADirectoryError/OSError even under UID 0
            blocker_file = Path(tmpdir) / "regular_blocker"
            blocker_file.write_text("occupied", encoding="utf-8")
            unwritable_target = blocker_file / "nested_journal.json"

            journal_svc = AnnealJournalService()
            export_res = journal_svc.export_all_atomic("LINE_FLOAT_01", "ep-1", "cfg-1", unwritable_target)
            self.assertTrue(export_res.degraded_export)
            self.assertEqual(export_res.error_code, "ERR_PERSISTENCE_UNWRITABLE")

    def test_journal_view_cache_hit_and_invalidation(self) -> None:
        cache = EpochCacheRegistry()
        cache.propagate_invalidation("ep-1", "cfg-1", ["anneal_journal"])
        journal_svc = AnnealJournalService(cache_registry=cache)

        v1 = journal_svc.get_journal_view("LINE_FLOAT_01", "ep-1", "cfg-1")
        v2 = journal_svc.get_journal_view("LINE_FLOAT_01", "ep-1", "cfg-1")
        self.assertFalse(v1["cache_hit"])
        self.assertTrue(v2["cache_hit"])

        cache.propagate_invalidation("ep-2", "cfg-2", ["anneal_journal"])
        v3 = journal_svc.get_journal_view("LINE_FLOAT_01", "ep-2", "cfg-2")
        self.assertFalse(v3["cache_hit"])

    def test_vouchers_reload_across_wal_store_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "reload.sqlite3"
            store1 = LehrWalStore(db_path)
            j1 = AnnealJournalService(store=store1)
            delta_svc = RibbonDeltaService()
            tomb_svc = ShatterTombstoneService()
            seg_svc = LehrZoneSegmentService()
            slots = delta_svc.ingest_batch("LINE_FLOAT_01", [_slot_dict(1, "S1", "75.000")]).accepted_slots
            snap = seg_svc.compile_segment("LINE_FLOAT_01", "ep-9", "cfg-9", slots, tomb_svc.load_fence("LINE_FLOAT_01"))
            j1.record_epoch_view("LINE_FLOAT_01", "ep-9", 2, "cfg-9", snap, tomb_svc.reconcile_tonnage("LINE_FLOAT_01", slots))
            store1.close()

            store2 = LehrWalStore(db_path)
            j2 = AnnealJournalService(store=store2)
            vouchers = j2.list_vouchers("LINE_FLOAT_01")
            store2.close()
            self.assertEqual(len(vouchers), 1)
            self.assertEqual(vouchers[0].epoch_id, "ep-9")


if __name__ == "__main__":
    unittest.main()
