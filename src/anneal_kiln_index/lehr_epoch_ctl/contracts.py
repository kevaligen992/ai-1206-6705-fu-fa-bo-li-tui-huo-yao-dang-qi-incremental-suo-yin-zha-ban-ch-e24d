"""Data contracts for generation pointer state, atomic transitions, and stage DAG validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

from anneal_kiln_index.lehr_zone_seg.contracts import ZoneSegmentSnapshot
from anneal_kiln_index.ribbon_delta_in.contracts import RibbonSlotEvent
from anneal_kiln_index.shatter_tombstone.contracts import RevocationFence


@dataclass(frozen=True)
class EpochPointerState:
    """Current committed generation pointer for an annealing kiln line."""

    kiln_id: str
    active_epoch_id: str
    epoch_version: int
    config_hash: str
    previous_epoch_id: str | None = None
    updated_at_utc: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kiln_id": self.kiln_id,
            "active_epoch_id": self.active_epoch_id,
            "epoch_version": self.epoch_version,
            "config_hash": self.config_hash,
            "previous_epoch_id": self.previous_epoch_id,
            "updated_at_utc": self.updated_at_utc,
        }


@dataclass(frozen=True)
class EpochTransitionResult:
    """Atomic result of an epoch switch or shatter-abort rollback."""

    action: str
    pointer: EpochPointerState
    invalidated_modules: Tuple[str, ...]
    evicted_cache_counts: Dict[str, int]
    active_slot_count: int
    purged_tombstone_count: int
    voucher_id: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "pointer": self.pointer.to_dict(),
            "invalidated_modules": list(self.invalidated_modules),
            "evicted_cache_counts": dict(self.evicted_cache_counts),
            "active_slot_count": self.active_slot_count,
            "purged_tombstone_count": self.purged_tombstone_count,
            "voucher_id": self.voucher_id,
        }


@dataclass(frozen=True)
class StageDagReport:
    """Result of non-recursive Tarjan SCC check on upstream-to-downstream stage dependencies."""

    acyclic: bool
    topological_order: Tuple[str, ...] = field(default_factory=tuple)
    sccs: Tuple[Tuple[str, ...], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class ActiveScheduleView:
    """One consistent schedule view: pinned pointer, hydrated slots, effective fence, snapshot.

    Every downstream candidate credential that consumes this bundle derives both its candidate
    set and its calibration scores from this single version, never from a mix of reads.
    """

    pointer: EpochPointerState
    slots: Tuple[RibbonSlotEvent, ...]
    fence: RevocationFence
    snapshot: ZoneSegmentSnapshot
