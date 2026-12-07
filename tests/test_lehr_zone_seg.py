"""Unit tests for lehr_zone_seg half-open inverted segments, compaction, and cache invalidation."""

from decimal import Decimal
import unittest

from anneal_kiln_index.core import EpochCacheRegistry, InvalidHalfOpenIntervalError
from anneal_kiln_index.lehr_zone_seg import LehrZoneSegmentService
from anneal_kiln_index.ribbon_delta_in import RibbonDeltaService
from anneal_kiln_index.shatter_tombstone import ShatterTombstoneService


def _mk_slot(seq: int, slot_id: str, zone: str, thk: float, wid: int, tonnage: str = "100.000"):
    return {
        "seq": seq,
        "slot_id": slot_id,
        "kiln_id": "LINE_FLOAT_01",
        "zone": zone,
        "thickness_mm": thk,
        "width_mm": wid,
        "ramp_c_per_min": 3.5,
        "target_temp_c": 520.0,
        "tonnage": tonnage,
        "window_start": "2026-12-06T08:00:00Z",
        "window_end": "2026-12-06T12:00:00Z",
        "exposure_rank": 1,
        "thermal_profile": [520.0, 500.0],
        "sensor_series": [3.2, 3.4],
        "residual_stress_mpa": 3.3,
        "edge_bow_mm": 0.20,
    }


class TestLehrZoneSeg(unittest.TestCase):
    def test_half_open_thickness_band_no_double_count(self) -> None:
        seg_svc = LehrZoneSegmentService()
        # Band intervals: [1.1, 3.0), [3.0, 6.0), [6.0, 12.0), [12.0, 22.0)
        self.assertEqual(seg_svc.resolve_thickness_band(2.99), "THK_ULTRA_THIN")
        self.assertEqual(seg_svc.resolve_thickness_band(3.0), "THK_ARCH_STD")
        self.assertEqual(seg_svc.resolve_thickness_band(6.0), "THK_HEAVY_FLOAT")
        self.assertEqual(seg_svc.resolve_thickness_band(22.0), "OUT_OF_BAND")

        delta_svc = RibbonDeltaService()
        tomb_svc = ShatterTombstoneService()
        slots = delta_svc.ingest_batch(
            "LINE_FLOAT_01",
            [
                _mk_slot(1, "S_59", "B", 5.9, 2440, "100.000"),
                _mk_slot(2, "S_60", "B", 6.0, 2440, "150.000"),
            ],
        ).accepted_slots
        snap = seg_svc.compile_segment("LINE_FLOAT_01", "epoch-0", "cfg-1", slots, tomb_svc.load_fence("LINE_FLOAT_01"))
        self.assertEqual(snap.thickness_index["THK_ARCH_STD"], frozenset({"S_59"}))
        self.assertEqual(snap.thickness_index["THK_HEAVY_FLOAT"], frozenset({"S_60"}))
        self.assertEqual(snap.total_active_tonnage(), Decimal("250.000"))

    def test_half_open_width_band_partition(self) -> None:
        seg_svc = LehrZoneSegmentService()
        self.assertEqual(seg_svc.resolve_width_band(2439), "WID_NARROW")
        self.assertEqual(seg_svc.resolve_width_band(2440), "WID_STANDARD")
        self.assertEqual(seg_svc.resolve_width_band(3300), "WID_JUMBO")
        self.assertEqual(seg_svc.resolve_width_band(4200), "OUT_OF_BAND")

    def test_overlapping_custom_bands_rejected(self) -> None:
        bad_cfg = {
            "thickness_bands_mm": [
                {"band_id": "B1", "start_mm": 1.0, "end_mm": 6.0},
                {"band_id": "B2", "start_mm": 5.5, "end_mm": 12.0},
            ]
        }
        with self.assertRaises(InvalidHalfOpenIntervalError):
            LehrZoneSegmentService(zone_config=bad_cfg)

    def test_segment_compaction_prevents_tombstone_resurrection(self) -> None:
        delta_svc = RibbonDeltaService()
        tomb_svc = ShatterTombstoneService()
        seg_svc = LehrZoneSegmentService()

        slots = delta_svc.ingest_batch(
            "LINE_FLOAT_01",
            [_mk_slot(10, "S1", "A", 5.0, 2440), _mk_slot(11, "S2", "A", 5.0, 2440)],
        ).accepted_slots
        base_snap = seg_svc.compile_segment("LINE_FLOAT_01", "epoch-1", "cfg-a", slots, tomb_svc.load_fence("LINE_FLOAT_01"))
        self.assertEqual(base_snap.active_slot_count, 2)

        tomb_svc.record_aborts(
            "LINE_FLOAT_01",
            [
                {
                    "tombstone_seq": 50,
                    "slot_id": "S1",
                    "kiln_id": "LINE_FLOAT_01",
                    "zone": "A",
                    "reason_code": "SHATTER_THERMAL_SHOCK",
                    "cullet_tonnage": "100.000",
                    "abort_utc": "2026-12-06T09:00:00Z",
                    "operator_id": "OP1",
                }
            ],
        )
        # Replay stale seq=40 for S1 during compaction; must NOT resurrect
        stale_delta = delta_svc.ingest_batch("LINE_FLOAT_01", [_mk_slot(40, "S1", "A", 5.0, 2440)]).accepted_slots
        compacted = seg_svc.compact_segment(
            base_snap,
            stale_delta,
            tomb_svc.load_fence("LINE_FLOAT_01"),
            new_epoch_id="epoch-2",
            new_config_hash="cfg-b",
        )
        self.assertNotIn("S1", compacted.postings_by_slot)
        self.assertIn("S2", compacted.postings_by_slot)
        self.assertGreaterEqual(compacted.purged_tombstone_count, 1)

    def test_config_hash_cache_hit_and_invalidation(self) -> None:
        cache = EpochCacheRegistry()
        cache.propagate_invalidation("epoch-1", "hash-v1", ["lehr_zone_seg"])
        seg_svc = LehrZoneSegmentService(cache_registry=cache)
        delta_svc = RibbonDeltaService()
        tomb_svc = ShatterTombstoneService()

        slots = delta_svc.ingest_batch("LINE_FLOAT_01", [_mk_slot(1, "S1", "B", 5.0, 2440)]).accepted_slots
        snap = seg_svc.compile_segment("LINE_FLOAT_01", "epoch-1", "hash-v1", slots, tomb_svc.load_fence("LINE_FLOAT_01"))

        r1 = seg_svc.lookup_candidates(snap, "B", 5.0, 2440)
        r2 = seg_svc.lookup_candidates(snap, "B", 5.0, 2440)
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)

        # Invalidate cache with new config hash
        cache.propagate_invalidation("epoch-1", "hash-v2", ["lehr_zone_seg"])
        r3 = seg_svc.lookup_candidates(snap, "B", 5.0, 2440)
        self.assertFalse(r3.cache_hit)

    def test_snapshot_digest_deterministic_across_input_order(self) -> None:
        delta_svc = RibbonDeltaService()
        tomb_svc = ShatterTombstoneService()
        seg_svc = LehrZoneSegmentService()
        s1 = delta_svc.ingest_batch("LINE_FLOAT_01", [_mk_slot(1, "S1", "A", 4.0, 2000), _mk_slot(2, "S2", "A", 4.0, 2000)]).accepted_slots
        s2 = list(reversed(s1))
        fence = tomb_svc.load_fence("LINE_FLOAT_01")
        snap1 = seg_svc.compile_segment("LINE_FLOAT_01", "e1", "h1", s1, fence)
        snap2 = seg_svc.compile_segment("LINE_FLOAT_01", "e1", "h1", s2, fence)
        self.assertEqual(snap1.snapshot_digest, snap2.snapshot_digest)


if __name__ == "__main__":
    unittest.main()
