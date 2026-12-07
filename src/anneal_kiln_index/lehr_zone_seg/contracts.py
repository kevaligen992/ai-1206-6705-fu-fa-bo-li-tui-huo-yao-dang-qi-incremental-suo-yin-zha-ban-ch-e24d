"""Data contracts for half-open thickness/width bands and immutable inverted kiln segments."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Dict, FrozenSet, Tuple

from anneal_kiln_index.ribbon_delta_in.contracts import RibbonSlotEvent


@dataclass(frozen=True)
class BandInterval:
    """Half-open numeric dimension band [start_val, end_val)."""

    band_id: str
    start_val: float
    end_val: float

    def contains(self, value: float) -> bool:
        return self.start_val <= value < self.end_val


@dataclass(frozen=True)
class PostingEntry:
    """Immutable inverted posting entry for an active annealing slot."""

    slot_id: str
    seq: int
    zone: str
    thickness_band_id: str
    width_band_id: str
    thickness_mm: float
    width_mm: int
    ramp_c_per_min: float
    tonnage: Decimal
    window_start_ts: int
    window_end_ts: int
    exposure_rank: int
    thermal_profile: Tuple[float, ...]
    sensor_series: Tuple[float, ...]
    residual_stress_mpa: float
    edge_bow_mm: float

    @classmethod
    def from_slot(
        cls,
        slot: RibbonSlotEvent,
        thickness_band_id: str,
        width_band_id: str,
    ) -> PostingEntry:
        return cls(
            slot_id=slot.slot_id,
            seq=slot.seq,
            zone=slot.zone,
            thickness_band_id=thickness_band_id,
            width_band_id=width_band_id,
            thickness_mm=slot.thickness_mm,
            width_mm=slot.width_mm,
            ramp_c_per_min=slot.ramp_c_per_min,
            tonnage=slot.tonnage,
            window_start_ts=slot.window.start_ts,
            window_end_ts=slot.window.end_ts,
            exposure_rank=slot.exposure_rank,
            thermal_profile=slot.thermal_profile,
            sensor_series=slot.sensor_series,
            residual_stress_mpa=slot.residual_stress_mpa,
            edge_bow_mm=slot.edge_bow_mm,
        )


@dataclass(frozen=True)
class ZoneSegmentSnapshot:
    """Immutable committed inverted segment generation snapshot."""

    kiln_id: str
    epoch_id: str
    config_hash: str
    snapshot_digest: str
    postings_by_slot: Dict[str, PostingEntry]
    zone_index: Dict[str, FrozenSet[str]]
    thickness_index: Dict[str, FrozenSet[str]]
    width_index: Dict[str, FrozenSet[str]]
    purged_tombstone_count: int = 0
    purged_zones: FrozenSet[str] = frozenset()

    @property
    def active_slot_count(self) -> int:
        return len(self.postings_by_slot)

    def total_active_tonnage(self) -> Decimal:
        return sum((p.tonnage for p in self.postings_by_slot.values()), Decimal("0.000"))

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "kiln_id": self.kiln_id,
            "epoch_id": self.epoch_id,
            "config_hash": self.config_hash,
            "snapshot_digest": self.snapshot_digest,
            "active_slot_count": self.active_slot_count,
            "purged_tombstone_count": self.purged_tombstone_count,
            "total_active_tonnage": str(self.total_active_tonnage()),
            "zones": {k: sorted(v) for k, v in sorted(self.zone_index.items())},
        }


@dataclass(frozen=True)
class SegmentLookupResult:
    """Result of an inverted segment lookup including cache hit provenance."""

    epoch_id: str
    config_hash: str
    cache_hit: bool
    matched_postings: Tuple[PostingEntry, ...] = field(default_factory=tuple)
    thickness_band_id: str = "UNMATCHED"
    width_band_id: str = "UNMATCHED"
