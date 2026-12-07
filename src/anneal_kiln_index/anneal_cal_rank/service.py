"""Public service facade for batch-invariant calibrated kiln slot scoring and OOD checking."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Dict, List, Optional, Sequence, Tuple

from anneal_kiln_index.kiln_slot_seek.contracts import SeekCandidate

from .cal_scorer import (
    DEFAULT_ZONE_STATS,
    compute_ece,
    decimal_softmax_oracle,
    helmholtz_free_energy,
    score_dynamic_padded_batch,
    score_single_slot,
    shifted_logsumexp,
    stable_softmax,
)
from .contracts import (
    BatchSlotInput,
    CalibratedCandidateRank,
    CalibrationRankReport,
    ZoneCalibrationStats,
)


class AnnealCalRankService:
    """Calibrates and ranks kiln slot candidates with OOD energy guards and batch invariance."""

    def __init__(
        self,
        cal_policy: Optional[Dict[str, Any]] = None,
        zone_policy: Optional[Dict[str, Any]] = None,
    ) -> None:
        cal_cfg = (cal_policy or {}).get("calibration", {})
        self._temperature = float(cal_cfg.get("temperature", 1.38))
        self._free_energy_threshold = float(cal_cfg.get("ood_free_energy_threshold", -1.15))
        self._mahalanobis_threshold = float(cal_cfg.get("ood_mahalanobis_threshold", 4.25))
        raw_stats = cal_cfg.get("zone_locked_stats", {})
        self._zone_stats: Dict[str, ZoneCalibrationStats] = dict(DEFAULT_ZONE_STATS)
        for z_key, vals in raw_stats.items():
            self._zone_stats[z_key.upper()] = ZoneCalibrationStats(
                zone=z_key.upper(),
                mean_stress=float(vals["mean_stress"]),
                std_stress=float(vals["std_stress"]),
                mean_bow=float(vals["mean_bow"]),
                std_bow=float(vals["std_bow"]),
            )
        env = (zone_policy or {}).get("supported_envelope", {})
        self._envelope: Dict[str, float] = {
            "min_thickness_mm": float(env.get("min_thickness_mm", 1.1)),
            "max_thickness_mm": float(env.get("max_thickness_mm", 22.0)),
            "min_width_mm": float(env.get("min_width_mm", 1600)),
            "max_width_mm": float(env.get("max_width_mm", 4200)),
            "min_ramp_c_per_min": float(env.get("min_ramp_c_per_min", 0.4)),
            "max_ramp_c_per_min": float(env.get("max_ramp_c_per_min", 12.0)),
        }

    def rank_seek_candidates(self, candidates: Sequence[SeekCandidate]) -> CalibrationRankReport:
        if not candidates:
            return CalibrationRankReport(
                status_code="ERR_NO_CANDIDATES_TO_CALIBRATE",
                temperature=self._temperature,
                ood_rejected_count=0,
                ranked_candidates=(),
            )
        batch_inputs = [
            BatchSlotInput(
                slot_id=c.slot_id,
                zone=c.zone,
                thickness_mm=c.thickness_mm,
                width_mm=c.width_mm,
                ramp_c_per_min=c.ramp_c_per_min,
                rrf_score=c.rrf_score,
                sensor_series=c.sensor_series,
                residual_stress_mpa=c.residual_stress_mpa,
                edge_bow_mm=c.edge_bow_mm,
            )
            for c in candidates
        ]
        scored = score_dynamic_padded_batch(
            batch=batch_inputs,
            zone_stats_map=self._zone_stats,
            temperature=self._temperature,
            free_energy_threshold=self._free_energy_threshold,
            mahalanobis_threshold=self._mahalanobis_threshold,
            envelope=self._envelope,
        )
        scored.sort(key=lambda r: (-r.final_rank_score, r.slot_id))
        ood_cnt = sum(1 for r in scored if r.ood_rejected)
        status = "OK" if ood_cnt < len(scored) else "ERR_ALL_CANDIDATES_OOD_REJECTED"
        return CalibrationRankReport(
            status_code=status,
            temperature=self._temperature,
            ood_rejected_count=ood_cnt,
            ranked_candidates=tuple(scored),
        )

    def score_single(self, item: BatchSlotInput) -> CalibratedCandidateRank:
        return score_single_slot(
            item=item,
            zone_stats_map=self._zone_stats,
            temperature=self._temperature,
            free_energy_threshold=self._free_energy_threshold,
            mahalanobis_threshold=self._mahalanobis_threshold,
            envelope=self._envelope,
        )

    def score_batch(self, items: Sequence[BatchSlotInput]) -> List[CalibratedCandidateRank]:
        return score_dynamic_padded_batch(
            batch=items,
            zone_stats_map=self._zone_stats,
            temperature=self._temperature,
            free_energy_threshold=self._free_energy_threshold,
            mahalanobis_threshold=self._mahalanobis_threshold,
            envelope=self._envelope,
        )

    def check_ood_logits(self, logits: Sequence[float], thickness_mm: float = 5.0, width_mm: int = 2440, ramp: float = 3.5) -> Dict[str, Any]:
        probs = stable_softmax(logits, temperature=self._temperature)
        energy = helmholtz_free_energy(logits, temperature=self._temperature)
        out_env = (
            thickness_mm < self._envelope["min_thickness_mm"]
            or thickness_mm > self._envelope["max_thickness_mm"]
            or width_mm < self._envelope["min_width_mm"]
            or width_mm > self._envelope["max_width_mm"]
            or ramp < self._envelope["min_ramp_c_per_min"]
            or ramp > self._envelope["max_ramp_c_per_min"]
        )
        ood_rejected = out_env or energy > self._free_energy_threshold
        return {
            "probs": list(probs),
            "prob_sum": sum(probs),
            "free_energy": energy,
            "ood_rejected": ood_rejected,
            "decision_code": "ERR_OOD_GLASS_SPEC" if ood_rejected else "CALIBRATED_ACCEPT",
        }

    def oracle_softmax(self, logits: Sequence[float]) -> Tuple[Decimal, ...]:
        return decimal_softmax_oracle(logits, temperature=self._temperature)

    def logsumexp(self, logits: Sequence[float]) -> float:
        return shifted_logsumexp(logits)

    def expected_calibration_error(self, confidences: Sequence[float], labels: Sequence[int], num_bins: int = 10) -> float:
        return compute_ece(confidences, labels, num_bins=num_bins)
