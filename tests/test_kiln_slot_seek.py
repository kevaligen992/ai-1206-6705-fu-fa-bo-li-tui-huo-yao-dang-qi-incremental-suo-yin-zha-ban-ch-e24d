"""Unit tests for kiln_slot_seek multi-path RRF fusion, IPS debiasing, and empty-pool safety."""

import unittest

from anneal_kiln_index.core import EpochCacheRegistry
from anneal_kiln_index.kiln_slot_seek import KilnSeekQuery, KilnSlotSeekService, SeekStatus
from anneal_kiln_index.lehr_zone_seg import LehrZoneSegmentService
from anneal_kiln_index.ribbon_delta_in import RibbonDeltaService
from anneal_kiln_index.shatter_tombstone import ShatterTombstoneService


def _slot(seq: int, slot_id: str, zone: str, thk: float, wid: int, rank: int, profile):
    return {
        "seq": seq,
        "slot_id": slot_id,
        "kiln_id": "LINE_FLOAT_01",
        "zone": zone,
        "thickness_mm": thk,
        "width_mm": wid,
        "ramp_c_per_min": 3.5,
        "target_temp_c": profile[0] if profile and profile[0] >= 20.0 else 500.0,
        "tonnage": "120.000",
        "window_start": "2026-12-06T08:00:00Z",
        "window_end": "2026-12-06T12:00:00Z",
        "exposure_rank": rank,
        "thermal_profile": profile,
        "sensor_series": [3.2, 3.3],
        "residual_stress_mpa": 3.2,
        "edge_bow_mm": 0.20,
    }


class TestKilnSlotSeek(unittest.TestCase):
    def _build_services(self):
        cache = EpochCacheRegistry()
        cache.propagate_invalidation("epoch-1", "cfg-seek", ["lehr_zone_seg", "kiln_slot_seek"])
        seg_svc = LehrZoneSegmentService(cache_registry=cache)
        seek_svc = KilnSlotSeekService(segment_service=seg_svc, cache_registry=cache)
        return cache, seg_svc, seek_svc

    def test_rrf_scale_invariance_and_ips_debiasing(self) -> None:
        _, seg_svc, seek_svc = self._build_services()
        delta_svc = RibbonDeltaService()
        tomb_svc = ShatterTombstoneService()

        # HEAD_EXPOSED has rank=1 (high exposure bias), TAIL_MATCH has rank=8 (tail slot with ideal thermal profile)
        slots = delta_svc.ingest_batch(
            "LINE_FLOAT_01",
            [
                _slot(1, "HEAD_EXPOSED", "B", 5.2, 2440, rank=1, profile=[510.0, 200.0, 100.0, 50.0]),
                _slot(2, "TAIL_MATCH", "B", 5.0, 2440, rank=8, profile=[510.0, 495.0, 480.0, 466.0]),
            ],
        ).accepted_slots
        snap = seg_svc.compile_segment("LINE_FLOAT_01", "epoch-1", "cfg-seek", slots, tomb_svc.load_fence("LINE_FLOAT_01"))

        q_unit = KilnSeekQuery("LINE_FLOAT_01", "B", 5.0, 2440, 3.5, (510.0, 495.0, 480.0, 466.0), top_k=2, lexical_scale=1.0)
        q_scaled = KilnSeekQuery("LINE_FLOAT_01", "B", 5.0, 2440, 3.5, (510.0, 495.0, 480.0, 466.0), top_k=2, lexical_scale=1000.0)

        res_unit = seek_svc.seek(snap, q_unit)
        res_scaled = seek_svc.seek(snap, q_scaled)
        self.assertEqual(res_unit.status, SeekStatus.OK)
        self.assertEqual([c.slot_id for c in res_unit.candidates], [c.slot_id for c in res_scaled.candidates])
        # Tail slot is recovered to #1 via IPS debiasing + RRF
        self.assertEqual(res_unit.candidates[0].slot_id, "TAIL_MATCH")
        self.assertGreater(res_unit.candidates[0].ips_weight, res_unit.candidates[1].ips_weight)

    def test_anti_naive_sum_flips_when_lexical_scaled_whereas_rrf_stable(self) -> None:
        _, seg_svc, seek_svc = self._build_services()
        delta_svc = RibbonDeltaService()
        tomb_svc = ShatterTombstoneService()

        # S_LEX_HIGH has slightly better structural match but orthogonal thermal vector
        # S_COS_HIGH has slightly lower structural match (thickness 5.5 vs 5.0) but exact thermal profile
        slots = delta_svc.ingest_batch(
            "LINE_FLOAT_01",
            [
                _slot(1, "S_LEX_HIGH", "B", 5.0, 2440, rank=1, profile=[1.0, 0.0, 0.0, 0.0]),
                _slot(2, "S_COS_HIGH", "B", 5.5, 2440, rank=1, profile=[510.0, 495.0, 480.0, 466.0]),
            ],
        ).accepted_slots
        snap = seg_svc.compile_segment("LINE_FLOAT_01", "epoch-1", "cfg-seek", slots, tomb_svc.load_fence("LINE_FLOAT_01"))

        q_1 = KilnSeekQuery("LINE_FLOAT_01", "B", 5.0, 2440, 3.5, (510.0, 495.0, 480.0, 466.0), top_k=2, lexical_scale=0.01)
        q_1000 = KilnSeekQuery("LINE_FLOAT_01", "B", 5.0, 2440, 3.5, (510.0, 495.0, 480.0, 466.0), top_k=2, lexical_scale=1000.0)
        r1 = seek_svc.seek(snap, q_1)
        r2 = seek_svc.seek(snap, q_1000)

        # Under naive raw sum: lex*0.01 + cos picks S_COS_HIGH, while lex*1000 + cos picks S_LEX_HIGH
        naive_top_small = max(r1.candidates, key=lambda c: c.lexical_score + c.cosine_score).slot_id
        naive_top_large = max(r2.candidates, key=lambda c: c.lexical_score + c.cosine_score).slot_id
        self.assertNotEqual(naive_top_small, naive_top_large)

        # Under RRF: order is identical regardless of 100,000x lexical scale
        self.assertEqual([c.slot_id for c in r1.candidates], [c.slot_id for c in r2.candidates])

    def test_empty_and_all_tombstoned_pool_safe_status(self) -> None:
        _, seg_svc, seek_svc = self._build_services()
        delta_svc = RibbonDeltaService()
        tomb_svc = ShatterTombstoneService()

        # Empty zone query
        empty_snap = seg_svc.compile_segment("LINE_FLOAT_01", "epoch-1", "cfg-seek", [], tomb_svc.load_fence("LINE_FLOAT_01"))
        q = KilnSeekQuery("LINE_FLOAT_01", "F", 18.0, 4000, 4.0, (200.0, 160.0), top_k=5)
        res_empty = seek_svc.seek(empty_snap, q)
        self.assertEqual(res_empty.status, SeekStatus.EMPTY_CANDIDATE_POOL)
        self.assertEqual(res_empty.candidates, ())

        # All matching slots tombstoned
        slots = delta_svc.ingest_batch("LINE_FLOAT_01", [_slot(10, "S_DEAD", "F", 18.0, 4000, 1, [200.0, 160.0])]).accepted_slots
        tomb_svc.record_aborts(
            "LINE_FLOAT_01",
            [
                {
                    "tombstone_seq": 20,
                    "slot_id": "S_DEAD",
                    "kiln_id": "LINE_FLOAT_01",
                    "zone": "F",
                    "reason_code": "CULLET_DROP_BLOCK",
                    "cullet_tonnage": "120.000",
                    "abort_utc": "2026-12-06T10:00:00Z",
                    "operator_id": "OP1",
                }
            ],
        )
        fence = tomb_svc.load_fence("LINE_FLOAT_01")
        snap_tomb = seg_svc.compile_segment("LINE_FLOAT_01", "epoch-1", "cfg-seek", slots, fence)
        res_tomb = seek_svc.seek(snap_tomb, q, fence=fence)
        self.assertEqual(res_tomb.status, SeekStatus.ALL_CANDIDATES_TOMBSTONED)
        self.assertEqual(res_tomb.candidates, ())

    def test_pool_eval_metrics_zero_division_guard(self) -> None:
        _, _, seek_svc = self._build_services()
        m_empty_ret = seek_svc.evaluate_metrics([], ["S1", "S2"], k=5, tombstoned_pool_size=0)
        self.assertEqual(m_empty_ret.status, SeekStatus.EMPTY_CANDIDATE_POOL)
        self.assertEqual(m_empty_ret.ndcg_at_k, 0.0)
        self.assertEqual(m_empty_ret.empty_pool_count, 1)

        m_empty_rel = seek_svc.evaluate_metrics(["S1"], [], k=5)
        self.assertEqual(m_empty_rel.status, SeekStatus.EMPTY_CANDIDATE_POOL)
        self.assertEqual(m_empty_rel.precision_at_k, 0.0)

        m_ok = seek_svc.evaluate_metrics(["S1", "S2"], ["S1"], k=2)
        self.assertEqual(m_ok.status, SeekStatus.OK)
        self.assertAlmostEqual(m_ok.ndcg_at_k, 1.0, places=9)

    def test_zero_norm_thermal_profile_cosine_does_not_crash(self) -> None:
        _, seg_svc, seek_svc = self._build_services()
        delta_svc = RibbonDeltaService()
        tomb_svc = ShatterTombstoneService()
        slots = delta_svc.ingest_batch("LINE_FLOAT_01", [_slot(1, "S_ZERO", "A", 5.0, 2440, 1, [0.0, 0.0])]).accepted_slots
        snap = seg_svc.compile_segment("LINE_FLOAT_01", "epoch-1", "cfg-seek", slots, tomb_svc.load_fence("LINE_FLOAT_01"))
        res = seek_svc.seek(snap, KilnSeekQuery("LINE_FLOAT_01", "A", 5.0, 2440, 3.5, (0.0, 0.0)))
        self.assertEqual(res.status, SeekStatus.OK)
        self.assertEqual(res.candidates[0].cosine_score, 0.0)

    def test_seek_cache_invalidation_on_config_hash_change(self) -> None:
        cache, seg_svc, seek_svc = self._build_services()
        delta_svc = RibbonDeltaService()
        tomb_svc = ShatterTombstoneService()
        slots = delta_svc.ingest_batch("LINE_FLOAT_01", [_slot(1, "S1", "B", 5.0, 2440, 1, [500.0, 480.0])]).accepted_slots
        snap = seg_svc.compile_segment("LINE_FLOAT_01", "epoch-1", "cfg-seek", slots, tomb_svc.load_fence("LINE_FLOAT_01"))
        q = KilnSeekQuery("LINE_FLOAT_01", "B", 5.0, 2440, 3.5, (500.0, 480.0))

        r1 = seek_svc.seek(snap, q)
        r2 = seek_svc.seek(snap, q)
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)

        cache.propagate_invalidation("epoch-1", "cfg-seek-v2", ["lehr_zone_seg", "kiln_slot_seek"])
        r3 = seek_svc.seek(snap, q)
        self.assertFalse(r3.cache_hit)


if __name__ == "__main__":
    unittest.main()
