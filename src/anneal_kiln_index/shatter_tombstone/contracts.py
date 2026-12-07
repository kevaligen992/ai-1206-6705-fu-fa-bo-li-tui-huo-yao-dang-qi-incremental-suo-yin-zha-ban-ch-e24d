"""Data contracts for shatter-abort tombstones and non-resurrection revocation fences."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Dict, Tuple


VALID_ABORT_REASONS = (
    "SHATTER_THERMAL_SHOCK",
    "ROLLER_JAM_EDGE_CRACK",
    "CULLET_DROP_BLOCK",
    "TIN_BATH_DRAW_BREAK",
)


@dataclass(frozen=True)
class ShatterAbortEvent:
    """Emergency glass-breakage or roller-jam revocation event for an annealing slot."""

    tombstone_seq: int
    slot_id: str
    kiln_id: str
    zone: str
    reason_code: str
    cullet_tonnage: Decimal
    abort_utc: str
    operator_id: str
    epoch_id: str = "epoch-0"

    def to_storage_dict(self) -> Dict[str, Any]:
        return {
            "tombstone_seq": self.tombstone_seq,
            "slot_id": self.slot_id,
            "kiln_id": self.kiln_id,
            "zone": self.zone,
            "reason_code": self.reason_code,
            "cullet_tonnage": str(self.cullet_tonnage),
            "abort_utc": self.abort_utc,
            "operator_id": self.operator_id,
            "epoch_id": self.epoch_id,
        }


@dataclass(frozen=True)
class RevocationFence:
    """Immutable tombstone fence preventing slot resurrection across merges or epoch switches."""

    kiln_id: str
    revoked_seq_by_slot: Dict[str, int]
    reasons_by_slot: Dict[str, str]
    cullet_tonnage_by_slot: Dict[str, Decimal]

    def is_revoked(self, slot_id: str, slot_seq: int) -> bool:
        """Return True when a slot is fenced by a tombstone at or above slot_seq."""
        tomb_seq = self.revoked_seq_by_slot.get(slot_id)
        if tomb_seq is None:
            return False
        return slot_seq <= tomb_seq

    @property
    def revoked_count(self) -> int:
        return len(self.revoked_seq_by_slot)


@dataclass(frozen=True)
class TombstoneLedgerSummary:
    """Conserved tonnage and revocation accounting for a kiln line."""

    kiln_id: str
    recorded_aborts: int
    blocked_resurrections: int
    total_scheduled_tonnage: Decimal
    active_tonnage: Decimal
    tombstoned_tonnage: Decimal
    revoked_slot_ids: Tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kiln_id": self.kiln_id,
            "recorded_aborts": self.recorded_aborts,
            "blocked_resurrections": self.blocked_resurrections,
            "total_scheduled_tonnage": str(self.total_scheduled_tonnage),
            "active_tonnage": str(self.active_tonnage),
            "tombstoned_tonnage": str(self.tombstoned_tonnage),
            "conservation_delta": str(
                self.total_scheduled_tonnage - (self.active_tonnage + self.tombstoned_tonnage)
            ),
            "revoked_slot_ids": list(self.revoked_slot_ids),
        }
