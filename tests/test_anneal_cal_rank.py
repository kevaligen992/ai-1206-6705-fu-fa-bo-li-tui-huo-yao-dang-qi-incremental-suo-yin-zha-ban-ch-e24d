"""Unit tests for anneal_cal_rank shifted softmax, OOD energy detection, ECE, and batch invariance."""

import math
import unittest

from anneal_kiln_index.anneal_cal_rank import AnnealCalRankService, BatchSlotInput
from anneal_kiln_index.core import InvalidPayloadError


class TestAnnealCalRank(unittest.TestCase):
    def test_extreme_logits_shifted_softmax_no_overflow(self) -> None:
        svc = AnnealCalRankService()
        extreme_pos = [820.0, 818.0, 790.0, -500.0]
        extreme_neg = [-850.0, -852.0, -848.0, -900.0]

        # Anti-naive verification: unshifted math.exp(820.0) overflows IEEE-754 float64
        with self.assertRaises(OverflowError):
            _ = [math.exp(v) for v in extreme_pos]

        for vec in (extreme_pos, extreme_neg):
            res = svc.check_ood_logits(vec)
            oracle = svc.oracle_softmax(vec)
            self.assertAlmostEqual(res["prob_sum"], 1.0, places=12)
            for p_actual, p_oracle in zip(res["probs"], oracle):
                self.assertTrue(math.isfinite(p_actual))
                self.assertLess(abs(p_actual - float(p_oracle)), 1e-9)

            lse = svc.logsumexp(vec)
            self.assertTrue(math.isfinite(lse))

    def test_temperature_calibration_reduces_ece_and_ood_energy_rejects(self) -> None:
        # Overconfident uncalibrated logits across validation batch
        raw_logits_set = [
            ([3.6, 0.2, -0.5, -1.0], 1),
            ([3.4, 0.4, -0.4, -0.9], 0),
            ([2.8, 0.6, -0.2, -0.8], 1),
            ([3.1, 0.5, -0.3, -0.7], 0),
            ([4.0, 0.1, -0.6, -1.2], 1),
            ([2.5, 0.7, -0.1, -0.6], 1),
        ]
        svc_uncal = AnnealCalRankService({"calibration": {"temperature": 1.0}})
        svc_cal = AnnealCalRankService({"calibration": {"temperature": 2.2, "ood_free_energy_threshold": -1.15}})

        uncal_confs = [svc_uncal.check_ood_logits(l)["probs"][0] for l, _ in raw_logits_set]
        cal_confs = [svc_cal.check_ood_logits(l)["probs"][0] for l, _ in raw_logits_set]
        labels = [y for _, y in raw_logits_set]

        ece_uncal = svc_uncal.expected_calibration_error(uncal_confs, labels, num_bins=5)
        ece_cal = svc_cal.expected_calibration_error(cal_confs, labels, num_bins=5)
        self.assertLess(ece_cal, ece_uncal)

        # Flat/ambiguous OOD logits + extreme unsupported glass dimensions must trigger rejection
        ood_flat = svc_cal.check_ood_logits([0.1, 0.05, -0.05, -0.1])
        self.assertTrue(ood_flat["ood_rejected"])
        self.assertEqual(ood_flat["decision_code"], "ERR_OOD_GLASS_SPEC")

        ood_geom = svc_cal.check_ood_logits([4.0, 1.0, 0.0, -1.0], thickness_mm=34.0, width_mm=4900, ramp=28.5)
        self.assertTrue(ood_geom["ood_rejected"])
        self.assertEqual(ood_geom["decision_code"], "ERR_OOD_GLASS_SPEC")

    def test_batch_invariance_under_dynamic_padding(self) -> None:
        svc = AnnealCalRankService()
        short_slot = BatchSlotInput(
            slot_id="SLOT-SHORT",
            zone="B",
            thickness_mm=5.0,
            width_mm=2440,
            ramp_c_per_min=3.5,
            rrf_score=0.016,
            sensor_series=(3.2, 3.4),
            residual_stress_mpa=3.3,
            edge_bow_mm=0.22,
        )
        long_slot = BatchSlotInput(
            slot_id="SLOT-LONG",
            zone="A",
            thickness_mm=8.0,
            width_mm=3300,
            ramp_c_per_min=4.2,
            rrf_score=0.014,
            sensor_series=(4.8, 4.9, 5.1, 4.7, 5.0, 4.85),
            residual_stress_mpa=4.8,
            edge_bow_mm=0.31,
        )
        outlier_slot = BatchSlotInput(
            slot_id="SLOT-OUTLIER",
            zone="F",
            thickness_mm=2.0,
            width_mm=2000,
            ramp_c_per_min=7.0,
            rrf_score=0.012,
            sensor_series=(1.7, 1.8, 1.9, 1.75),
            residual_stress_mpa=1.8,
            edge_bow_mm=0.14,
        )

        single_res = svc.score_single(short_slot)
        batch_res = svc.score_batch([short_slot, long_slot, outlier_slot])
        self.assertEqual(batch_res[0].slot_id, "SLOT-SHORT")
        self.assertLess(abs(single_res.final_rank_score - batch_res[0].final_rank_score), 1e-9)
        self.assertLess(abs(single_res.free_energy - batch_res[0].free_energy), 1e-9)
        for p1, p2 in zip(single_res.calibrated_probs, batch_res[0].calibrated_probs):
            self.assertLess(abs(p1 - p2), 1e-9)

    def test_mahalanobis_ood_rejection_on_extreme_stress_slot(self) -> None:
        svc = AnnealCalRankService()
        stressed_slot = BatchSlotInput(
            slot_id="SLOT-STRESSED",
            zone="B",
            thickness_mm=5.0,
            width_mm=2440,
            ramp_c_per_min=3.5,
            rrf_score=0.015,
            sensor_series=(12.5, 13.0, 12.8),
            residual_stress_mpa=12.8,
            edge_bow_mm=1.45,
        )
        res = svc.score_single(stressed_slot)
        self.assertTrue(res.ood_rejected)
        self.assertEqual(res.decision_code, "ERR_OOD_GLASS_SPEC")
        self.assertLess(res.final_rank_score, 0.0)

    def test_empty_candidate_list_returns_explicit_status(self) -> None:
        svc = AnnealCalRankService()
        report = svc.rank_seek_candidates([])
        self.assertEqual(report.status_code, "ERR_NO_CANDIDATES_TO_CALIBRATE")
        self.assertEqual(report.ranked_candidates, ())

    def test_non_finite_logits_raise_structured_error(self) -> None:
        svc = AnnealCalRankService()
        with self.assertRaises(InvalidPayloadError):
            svc.logsumexp([1.0, float("nan"), 2.0])
        with self.assertRaises(InvalidPayloadError):
            svc.logsumexp([])


if __name__ == "__main__":
    unittest.main()
