"""Unit tests for lehr_epoch_ctl WAL optimistic locking, rollback, DAG checks, and cache invalidation."""

import tempfile
import unittest
from pathlib import Path

from anneal_kiln_index.anneal_journal import AnnealJournalService
from anneal_kiln_index.core import (
    CyclicStageDependencyError,
    EpochCacheRegistry,
    LehrWalStore,
    StaleEpochConflictError,
)
from anneal_kiln_index.kiln_slot_seek import KilnSeekQuery, KilnSlotSeekService
from anneal_kiln_index.lehr_epoch_ctl import LehrEpochControlService
from anneal_kiln_index.lehr_zone_seg import LehrZoneSegmentService
from anneal_kiln_index.ribbon_delta_in import RibbonDeltaService
from anneal_kiln_index.shatter_tombstone import ShatterTombstoneService


def _delta(seq: int, slot_id: str, zone: str = "B"):
    return {
        "seq": seq,
        "slot_id": slot_id,
        "kiln_id": "LINE_FLOAT_01",
        "zone": zone,
        "thickness_mm": 5.0,
        "width_mm": 2440,
        "ramp_c_per_min": 3.5,
        "target_temp_c": 510.0,
        "tonnage": "125.000",
        "window_start": "2026-12-06T08:00:00Z",
        "window_end": "2026-12-06T12:00:00Z",
        "exposure_rank": 1,
        "thermal_profile": [510.0, 495.0, 480.0],
        "sensor_series": [3.2, 3.4],
        "residual_stress_mpa": 3.3,
        "edge_bow_mm": 0.21,
    }


class TestLehrEpochCtl(unittest.TestCase):
    def _setup_stack(self, db_path: Path):
        store = LehrWalStore(db_path)
        cache = EpochCacheRegistry()
        delta_svc = RibbonDeltaService(store=store)
        tomb_svc = ShatterTombstoneService(store=store)
        seg_svc = LehrZoneSegmentService(cache_registry=cache)
        seek_svc = KilnSlotSeekService(segment_service=seg_svc, cache_registry=cache)
        journal_svc = AnnealJournalService(store=store, cache_registry=cache)
        ctl = LehrEpochControlService(
            store=store,
            cache_registry=cache,
            segment_service=seg_svc,
            seek_service=seek_svc,
            tombstone_service=tomb_svc,
            journal_service=journal_svc,
        )
        return store, cache, delta_svc, tomb_svc, seg_svc, seek_svc, journal_svc, ctl

    def test_stale_epoch_version_rejected_without_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store, _, delta_svc, _, _, _, _, ctl = self._setup_stack(Path(tmpdir) / "ctl.sqlite3")
            try:
                p0 = ctl.get_or_init_pointer("LINE_FLOAT_01")
                delta_svc.ingest_batch("LINE_FLOAT_01", [_delta(1, "S1")], epoch_id=p0.active_epoch_id)
                res1 = ctl.switch_epoch("LINE_FLOAT_01", "epoch-1", expected_version=p0.epoch_version)
                self.assertEqual(res1.pointer.epoch_version, p0.epoch_version + 1)

                # Concurrent stale writer still holds p0.epoch_version
                with self.assertRaises(StaleEpochConflictError) as ctx:
                    ctl.switch_epoch("LINE_FLOAT_01", "epoch-rogue", expected_version=p0.epoch_version)
                self.assertEqual(ctx.exception.error_code, "ERR_STALE_EPOCH_VERSION")

                current = ctl.get_or_init_pointer("LINE_FLOAT_01")
                self.assertEqual(current.active_epoch_id, "epoch-1")
                self.assertEqual(current.epoch_version, res1.pointer.epoch_version)
            finally:
                store.close()

    def test_config_hash_change_invalidates_downstream_caches(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store, _, delta_svc, tomb_svc, seg_svc, seek_svc, journal_svc, ctl = self._setup_stack(
                Path(tmpdir) / "cache.sqlite3"
            )
            try:
                p0 = ctl.get_or_init_pointer("LINE_FLOAT_01")
                delta_svc.ingest_batch("LINE_FLOAT_01", [_delta(1, "S1")], epoch_id=p0.active_epoch_id)
                res1 = ctl.switch_epoch("LINE_FLOAT_01", "epoch-1", expected_version=p0.epoch_version)

                snap = ctl.compile_active_snapshot("LINE_FLOAT_01")
                fence = tomb_svc.load_fence("LINE_FLOAT_01")
                q = KilnSeekQuery("LINE_FLOAT_01", "B", 5.0, 2440, 3.5, (510.0, 495.0, 480.0))

                # Populate caches in all 3 modules: lehr_zone_seg, kiln_slot_seek, anneal_journal
                _ = seg_svc.lookup_candidates(snap, "B", 5.0, 2440)
                seg_hit = seg_svc.lookup_candidates(snap, "B", 5.0, 2440)
                self.assertTrue(seg_hit.cache_hit)

                _ = seek_svc.seek(snap, q, fence=fence)
                seek_hit = seek_svc.seek(snap, q, fence=fence)
                self.assertTrue(seek_hit.cache_hit)

                _ = journal_svc.get_journal_view("LINE_FLOAT_01", res1.pointer.active_epoch_id, res1.pointer.config_hash)
                journal_hit = journal_svc.get_journal_view(
                    "LINE_FLOAT_01", res1.pointer.active_epoch_id, res1.pointer.config_hash
                )
                self.assertTrue(journal_hit["cache_hit"])

                # Update policy -> new config_hash -> must evict caches in all 3 downstream modules
                refresh_res = ctl.update_policies(
                    "LINE_FLOAT_01",
                    cal_policy={"rrf_k": 30},
                    expected_version=res1.pointer.epoch_version,
                )
                self.assertNotEqual(refresh_res.pointer.config_hash, res1.pointer.config_hash)
                self.assertEqual(
                    set(refresh_res.invalidated_modules),
                    {"lehr_zone_seg", "kiln_slot_seek", "anneal_journal"},
                )
                self.assertGreaterEqual(refresh_res.evicted_cache_counts["lehr_zone_seg"], 1)
                self.assertGreaterEqual(refresh_res.evicted_cache_counts["kiln_slot_seek"], 1)
                self.assertGreaterEqual(refresh_res.evicted_cache_counts["anneal_journal"], 1)

                snap2 = ctl.compile_active_snapshot("LINE_FLOAT_01")
                seg_after = seg_svc.lookup_candidates(snap2, "B", 5.0, 2440)
                seek_after = seek_svc.seek(snap2, q, fence=fence)
                journal_after = journal_svc.get_journal_view(
                    "LINE_FLOAT_01", refresh_res.pointer.active_epoch_id, refresh_res.pointer.config_hash
                )
                self.assertFalse(seg_after.cache_hit)
                self.assertFalse(seek_after.cache_hit)
                self.assertFalse(journal_after["cache_hit"])
            finally:
                store.close()

    def test_rollback_preserves_shatter_tombstone_non_resurrection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store, _, delta_svc, tomb_svc, _, _, _, ctl = self._setup_stack(Path(tmpdir) / "rb.sqlite3")
            try:
                p0 = ctl.get_or_init_pointer("LINE_FLOAT_01")
                delta_svc.ingest_batch("LINE_FLOAT_01", [_delta(10, "S1"), _delta(11, "S2")], epoch_id=p0.active_epoch_id)
                sw1 = ctl.switch_epoch("LINE_FLOAT_01", "epoch-v1", expected_version=p0.epoch_version)
                self.assertEqual(sw1.active_slot_count, 2)

                tomb_svc.record_aborts(
                    "LINE_FLOAT_01",
                    [
                        {
                            "tombstone_seq": 50,
                            "slot_id": "S1",
                            "kiln_id": "LINE_FLOAT_01",
                            "zone": "B",
                            "reason_code": "ROLLER_JAM_EDGE_CRACK",
                            "cullet_tonnage": "125.000",
                            "abort_utc": "2026-12-06T09:15:00Z",
                            "operator_id": "OP2",
                        }
                    ],
                    epoch_id=sw1.pointer.active_epoch_id,
                )
                rb = ctl.rollback_epoch(
                    "LINE_FLOAT_01",
                    expected_version=sw1.pointer.epoch_version,
                    operator_id="OP2",
                    rollback_reason="ROLLER_JAM_ABORT",
                )
                self.assertEqual(rb.pointer.active_epoch_id, "epoch-0")
                self.assertEqual(rb.active_slot_count, 1)
                self.assertEqual(rb.purged_tombstone_count, 1)
            finally:
                store.close()

    def test_pipeline_dag_validation_acyclic_and_cyclic_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store, _, _, _, _, _, _, ctl = self._setup_stack(Path(tmpdir) / "dag.sqlite3")
            try:
                report = ctl.validate_pipeline_dag()
                self.assertTrue(report.acyclic)
                self.assertIn("ribbon_delta_in", report.topological_order)

                cyclic = {"A": ["B"], "B": ["C"], "C": ["A"]}
                with self.assertRaises(CyclicStageDependencyError) as ctx:
                    ctl.validate_pipeline_dag(cyclic)
                self.assertEqual(ctx.exception.error_code, "ERR_CYCLIC_STAGE_DEPENDENCY")
            finally:
                store.close()

    def test_stale_rollback_version_conflict_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store, _, _, _, _, _, _, ctl = self._setup_stack(Path(tmpdir) / "rb_conflict.sqlite3")
            try:
                p0 = ctl.get_or_init_pointer("LINE_FLOAT_01")
                _ = ctl.switch_epoch("LINE_FLOAT_01", "epoch-v1", expected_version=p0.epoch_version)
                with self.assertRaises(StaleEpochConflictError):
                    ctl.rollback_epoch("LINE_FLOAT_01", expected_version=p0.epoch_version, operator_id="OP_LATE")
            finally:
                store.close()

    def test_empty_target_epoch_id_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store, _, _, _, _, _, _, ctl = self._setup_stack(Path(tmpdir) / "empty_ep.sqlite3")
            try:
                p0 = ctl.get_or_init_pointer("LINE_FLOAT_01")
                with self.assertRaises(Exception):
                    ctl.switch_epoch("LINE_FLOAT_01", "   ", expected_version=p0.epoch_version)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
