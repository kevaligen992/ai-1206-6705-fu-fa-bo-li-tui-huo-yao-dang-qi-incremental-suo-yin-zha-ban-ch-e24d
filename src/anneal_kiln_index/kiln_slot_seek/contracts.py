"""Data contracts for multi-path kiln slot lookup, RRF+IPS fusion, and empty-pool status codes."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Tuple


class SeekStatus(str, Enum):
    OK = "OK"
    EMPTY_CANDIDATE_POOL = "ERR_EMPTY_CANDIDATE_POOL"
    ALL_CANDIDATES_TOMBSTONED = "ERR_ALL_CANDIDATES_TOMBSTONED"


@dataclass(frozen=True)
class KilnSeekQuery:
    """Scheduler query specifying target lehr zone, dimensions, ramp rate, and thermal profile."""

    kiln_id: str
    zone: str
    thickness_mm: float
    width_mm: int
    ramp_c_per_min: float
    desired_thermal_profile: Tuple[float, ...]
    top_k: int = 5
    lexical_scale: float = 1.0


@dataclass(frozen=True)
class SeekCandidate:
    """Fused candidate slot with lexical, thermal-cosine, IPS-debiased, and RRF scores."""

    slot_id: str
    zone: str
    thickness_mm: float
    width_mm: int
    ramp_c_per_min: float
    exposure_rank: int
    lexical_score: float
    cosine_score: float
    ips_weight: float
    lexical_rank: int
    thermal_rank: int
    rrf_score: float
    sensor_series: Tuple[float, ...]
    residual_stress_mpa: float
    edge_bow_mm: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "zone": self.zone,
            "thickness_mm": self.thickness_mm,
            "width_mm": self.width_mm,
            "ramp_c_per_min": self.ramp_c_per_min,
            "exposure_rank": self.exposure_rank,
            "lexical_score": round(self.lexical_score, 6),
            "cosine_score": round(self.cosine_score, 6),
            "ips_weight": round(self.ips_weight, 6),
            "lexical_rank": self.lexical_rank,
            "thermal_rank": self.thermal_rank,
            "rrf_score": round(self.rrf_score, 8),
        }


@dataclass(frozen=True)
class SeekResponse:
    """Multi-path candidate seek result with explicit empty-pool safety status."""

    status: SeekStatus
    epoch_id: str
    config_hash: str
    cache_hit: bool
    candidates: Tuple[SeekCandidate, ...] = field(default_factory=tuple)
    total_pool_size: int = 0
    tombstoned_pool_size: int = 0
    diagnostic_message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status.value,
            "epoch_id": self.epoch_id,
            "config_hash": self.config_hash,
            "cache_hit": self.cache_hit,
            "total_pool_size": self.total_pool_size,
            "tombstoned_pool_size": self.tombstoned_pool_size,
            "diagnostic_message": self.diagnostic_message,
            "candidates": [c.to_dict() for c in self.candidates],
        }


@dataclass(frozen=True)
class PoolEvalMetrics:
    """Safe IR evaluation metrics accounting for empty relevant or retrieved candidate pools."""

    precision_at_k: float
    recall_at_k: float
    ndcg_at_k: float
    empty_pool_count: int
    status: SeekStatus
