"""Data contracts for float-glass ribbon annealing delta ingestion and half-open schedule windows."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Dict, List, Tuple


VALID_LEHR_ZONES = ("A", "B", "C", "F")
VALID_DELTA_OPS = ("UPSERT", "REVOKE")


@dataclass(frozen=True)
class HalfOpenUtcWindow:
    """Strict half-open UTC schedule interval [start_ts, end_ts)."""

    start_ts: int
    end_ts: int
    start_iso: str
    end_iso: str

    def contains(self, instant_ts: int) -> bool:
        """Membership check enforcing start_ts <= instant_ts < end_ts."""
        return self.start_ts <= instant_ts < self.end_ts

    def overlaps(self, other: HalfOpenUtcWindow) -> bool:
        return self.start_ts < other.end_ts and other.start_ts < self.end_ts

    @property
    def duration_seconds(self) -> int:
        return self.end_ts - self.start_ts

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start_ts": self.start_ts,
            "end_ts": self.end_ts,
            "start_iso": self.start_iso,
            "end_iso": self.end_iso,
        }


@dataclass(frozen=True)
class RibbonSlotEvent:
    """Validated and normalized ribbon annealing kiln slot delta."""

    seq: int
    slot_id: str
    kiln_id: str
    zone: str
    thickness_mm: float
    width_mm: int
    ramp_c_per_min: float
    target_temp_c: float
    tonnage: Decimal
    window: HalfOpenUtcWindow
    exposure_rank: int
    thermal_profile: Tuple[float, ...]
    sensor_series: Tuple[float, ...]
    residual_stress_mpa: float
    edge_bow_mm: float
    op: str = "UPSERT"

    def to_storage_dict(self) -> Dict[str, Any]:
        return {
            "seq": self.seq,
            "slot_id": self.slot_id,
            "kiln_id": self.kiln_id,
            "zone": self.zone,
            "thickness_mm": self.thickness_mm,
            "width_mm": self.width_mm,
            "ramp_c_per_min": self.ramp_c_per_min,
            "target_temp_c": self.target_temp_c,
            "tonnage": str(self.tonnage),
            "window_start_ts": self.window.start_ts,
            "window_end_ts": self.window.end_ts,
            "window_start": self.window.start_iso,
            "window_end": self.window.end_iso,
            "exposure_rank": self.exposure_rank,
            "thermal_profile": list(self.thermal_profile),
            "sensor_series": list(self.sensor_series),
            "residual_stress_mpa": self.residual_stress_mpa,
            "edge_bow_mm": self.edge_bow_mm,
            "op": self.op,
        }


@dataclass(frozen=True)
class ZoneTonnageQuota:
    """Conserved tonnage allocation per kiln zone."""

    zone: str
    allocated_tonnage: Decimal
    share_bp: int


@dataclass(frozen=True)
class BatchIngestReport:
    """Summary of an incremental ribbon delta batch ingestion."""

    kiln_id: str
    accepted_count: int
    dedup_dropped_count: int
    rejected_count: int
    total_tonnage: Decimal
    max_seq: int
    accepted_slots: Tuple[RibbonSlotEvent, ...] = field(default_factory=tuple)
    rejected_reasons: Tuple[Dict[str, str], ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kiln_id": self.kiln_id,
            "accepted_count": self.accepted_count,
            "dedup_dropped_count": self.dedup_dropped_count,
            "rejected_count": self.rejected_count,
            "total_tonnage": str(self.total_tonnage),
            "max_seq": self.max_seq,
            "accepted_slot_ids": [s.slot_id for s in self.accepted_slots],
            "rejected_reasons": list(self.rejected_reasons),
        }
