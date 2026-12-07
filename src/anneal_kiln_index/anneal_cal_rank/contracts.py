"""Data contracts for calibrated thermal-stress scoring, OOD energy rejection, and batch invariance."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple


@dataclass(frozen=True)
class ZoneCalibrationStats:
    """Locked per-zone reference statistics guaranteeing batch invariance."""

    zone: str
    mean_stress: float
    std_stress: float
    mean_bow: float
    std_bow: float


@dataclass(frozen=True)
class BatchSlotInput:
    """Slot feature vector with variable-length sensor series for dynamic-padding tests."""

    slot_id: str
    zone: str
    thickness_mm: float
    width_mm: int
    ramp_c_per_min: float
    rrf_score: float
    sensor_series: Tuple[float, ...]
    residual_stress_mpa: float
    edge_bow_mm: float
    valid_mask: Tuple[bool, ...] = field(default_factory=tuple)

    def effective_mask(self) -> Tuple[bool, ...]:
        if self.valid_mask and len(self.valid_mask) == len(self.sensor_series):
            return self.valid_mask
        return tuple(True for _ in self.sensor_series)


@dataclass(frozen=True)
class CalibratedCandidateRank:
    """Calibrated probability, Helmholtz free energy, and OOD decision for a single slot."""

    slot_id: str
    zone: str
    raw_logits: Tuple[float, ...]
    calibrated_probs: Tuple[float, ...]
    prime_confidence: float
    free_energy: float
    mahalanobis_dist: float
    ood_rejected: bool
    decision_code: str
    final_rank_score: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "zone": self.zone,
            "calibrated_probs": [round(p, 9) for p in self.calibrated_probs],
            "prime_confidence": round(self.prime_confidence, 9),
            "free_energy": round(self.free_energy, 9),
            "mahalanobis_dist": round(self.mahalanobis_dist, 9),
            "ood_rejected": self.ood_rejected,
            "decision_code": self.decision_code,
            "final_rank_score": round(self.final_rank_score, 9),
        }


@dataclass(frozen=True)
class CalibrationRankReport:
    """Ranked calibration output across all evaluated candidate slots."""

    status_code: str
    temperature: float
    ood_rejected_count: int
    ranked_candidates: Tuple[CalibratedCandidateRank, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status_code": self.status_code,
            "temperature": self.temperature,
            "ood_rejected_count": self.ood_rejected_count,
            "ranked_candidates": [c.to_dict() for c in self.ranked_candidates],
        }
