"""Unit tests for ribbon_delta_in ingestion, UTC half-open intervals, and quota conservation."""

from decimal import Decimal
import unittest

from anneal_kiln_index.core import InvalidHalfOpenIntervalError, InvalidPayloadError
from anneal_kiln_index.ribbon_delta_in import RibbonDeltaService


def _sample_delta(
    seq: int = 10,
    slot_id: str = "SLOT-A-01",
    zone: str = "A",
    tonnage: str = "100.000",
    start: str = "2026-12-06T08:00:00Z",
    end: str = "2026-12-06T12:00:00Z",
):
    return {
        "seq": seq,
        "slot_id": slot_id,
        "kiln_id": "LINE_FLOAT_01",
        "zone": zone,
        "thickness_mm": 5.0,
        "width_mm": 2440,
        "ramp_c_per_min": 3.5,
        "target_temp_c": 575.0,
        "tonnage": tonnage,
        "window_start": start,
        "window_end": end,
        "exposure_rank": 1,
        "thermal_profile": [575.0, 555.0],
        "sensor_series": [4.6, 4.8],
        "residual_stress_mpa": 4.5,
        "edge_bow_mm": 0.25,
    }


class TestRibbonDeltaIn(unittest.TestCase):
    def test_ingest_valid_batch_and_decimal_tonnage_sum(self) -> None:
        svc = RibbonDeltaService()
        report = svc.ingest_batch(
            "LINE_FLOAT_01",
            [
                _sample_delta(seq=11, slot_id="SLOT-A-11", tonnage="120.125"),
                _sample_delta(seq=12, slot_id="SLOT-B-12", zone="B", tonnage="84.375"),
            ],
        )
        self.assertEqual(report.accepted_count, 2)
        self.assertEqual(report.dedup_dropped_count, 0)
        self.assertEqual(report.total_tonnage, Decimal("204.500"))
        self.assertEqual(report.max_seq, 12)

    def test_monotonic_seq_deduplication_keeps_highest_only(self) -> None:
        svc = RibbonDeltaService()
        report = svc.ingest_batch(
            "LINE_FLOAT_01",
            [
                _sample_delta(seq=5, slot_id="SLOT-A-01", tonnage="50.000"),
                _sample_delta(seq=9, slot_id="SLOT-A-01", tonnage="75.500"),
                _sample_delta(seq=7, slot_id="SLOT-A-01", tonnage="60.000"),
            ],
        )
        self.assertEqual(report.accepted_count, 1)
        self.assertEqual(report.dedup_dropped_count, 2)
        self.assertEqual(report.accepted_slots[0].seq, 9)
        self.assertEqual(report.total_tonnage, Decimal("75.500"))

    def test_half_open_schedule_boundary_partition(self) -> None:
        svc = RibbonDeltaService()
        w_morning = svc.normalize_window("2026-12-06T04:00:00Z", "2026-12-06T08:00:00Z")
        w_noon = svc.normalize_window("2026-12-06T08:00:00Z", "2026-12-06T12:00:00Z")
        # 08:00:00Z belongs strictly to [08:00, 12:00) and NOT to [04:00, 08:00)
        ts_boundary = svc.parse_timestamp_utc("2026-12-06T08:00:00Z")
        self.assertFalse(w_morning.contains(ts_boundary))
        self.assertTrue(w_noon.contains(ts_boundary))

        # +08:00 offset at 12:00+08:00 equals 04:00Z -> belongs to [04:00Z, 08:00Z)
        report = svc.ingest_batch(
            "LINE_FLOAT_01",
            [
                _sample_delta(
                    seq=1,
                    slot_id="S1",
                    tonnage="110.000",
                    start="2026-12-06T12:00:00+08:00",
                    end="2026-12-06T16:00:00+08:00",
                ),
                _sample_delta(
                    seq=2,
                    slot_id="S2",
                    tonnage="90.000",
                    start="2026-12-06T08:00:00Z",
                    end="2026-12-06T12:00:00Z",
                ),
            ],
        )
        totals = svc.partition_schedule_tonnage(report.accepted_slots, [w_morning, w_noon])
        self.assertEqual(totals, [Decimal("110.000"), Decimal("90.000")])
        self.assertEqual(sum(totals, Decimal("0.000")), Decimal("200.000"))

    def test_inverted_or_zero_length_interval_rejected(self) -> None:
        svc = RibbonDeltaService()
        with self.assertRaises(InvalidHalfOpenIntervalError):
            svc.normalize_window("2026-12-06T08:00:00Z", "2026-12-06T08:00:00Z")
        with self.assertRaises(InvalidHalfOpenIntervalError):
            svc.normalize_window("2026-12-06T10:00:00Z", "2026-12-06T08:00:00Z")

    def test_naive_timestamp_and_non_finite_values_rejected(self) -> None:
        svc = RibbonDeltaService()
        with self.assertRaises(InvalidPayloadError):
            svc.parse_timestamp_utc("2026-12-06T08:00:00")
        bad_delta = _sample_delta()
        bad_delta["ramp_c_per_min"] = float("nan")
        with self.assertRaises(InvalidPayloadError):
            svc.ingest_batch("LINE_FLOAT_01", [bad_delta], strict=True)

    def test_largest_remainder_zone_quota_conservation(self) -> None:
        svc = RibbonDeltaService()
        target = Decimal("100.003")
        quotas = svc.split_zone_quota(target, {"A": 3000, "B": 3500, "C": 2000, "F": 1500})
        self.assertEqual(sum((q.allocated_tonnage for q in quotas), Decimal("0.000")), target)
        self.assertEqual(len(quotas), 4)


if __name__ == "__main__":
    unittest.main()
