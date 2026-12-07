"""Public service facade for shatter-abort tombstone recording and non-resurrection filtering."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from anneal_kiln_index.core import InvalidPayloadError, LehrWalStore
from anneal_kiln_index.ribbon_delta_in.contracts import RibbonSlotEvent

from .contracts import (
    RevocationFence,
    ShatterAbortEvent,
    TombstoneLedgerSummary,
    VALID_ABORT_REASONS,
)
from .tombstone_guard import (
    build_revocation_fence,
    filter_active_slots_against_fence,
    parse_shatter_abort_event,
    reconcile_tombstone_tonnage,
)


class ShatterTombstoneService:
    """Manages emergency shatter/roller-jam aborts and enforces monotonic tombstone fences."""

    def __init__(
        self,
        store: Optional[LehrWalStore] = None,
        allowed_reasons: Tuple[str, ...] = VALID_ABORT_REASONS,
    ) -> None:
        self._store = store
        self._allowed_reasons = allowed_reasons
        self._memory_aborts: Dict[str, List[ShatterAbortEvent]] = {}

    def record_aborts(
        self,
        kiln_id: str,
        raw_aborts: Sequence[Dict[str, Any]],
        epoch_id: str = "epoch-0",
    ) -> Dict[str, Any]:
        if not isinstance(raw_aborts, list) or not raw_aborts:
            raise InvalidPayloadError("Field 'aborts' must be a non-empty JSON array", "ERR_INVALID_ABORTS")
        recorded: List[ShatterAbortEvent] = []
        for raw in raw_aborts:
            ev = parse_shatter_abort_event(raw, allowed_reasons=self._allowed_reasons)
            if ev.kiln_id != kiln_id:
                raise InvalidPayloadError(
                    f"Abort slot {ev.slot_id} belongs to kiln={ev.kiln_id}, expected {kiln_id}",
                    "ERR_KILN_MISMATCH",
                )
            ev = ShatterAbortEvent(
                tombstone_seq=ev.tombstone_seq,
                slot_id=ev.slot_id,
                kiln_id=ev.kiln_id,
                zone=ev.zone,
                reason_code=ev.reason_code,
                cullet_tonnage=ev.cullet_tonnage,
                abort_utc=ev.abort_utc,
                operator_id=ev.operator_id,
                epoch_id=epoch_id,
            )
            if self._store is not None:
                self._store.upsert_tombstone(ev.to_storage_dict(), epoch_id=epoch_id)
            else:
                self._memory_aborts.setdefault(kiln_id, []).append(ev)
            recorded.append(ev)
        fence = self.load_fence(kiln_id)
        return {
            "kiln_id": kiln_id,
            "epoch_id": epoch_id,
            "recorded_count": len(recorded),
            "active_revoked_slots": sorted(fence.revoked_seq_by_slot.keys()),
        }

    def load_fence(self, kiln_id: str) -> RevocationFence:
        if self._store is not None:
            rows = self._store.list_tombstones(kiln_id)
            events = [
                ShatterAbortEvent(
                    tombstone_seq=int(r["tombstone_seq"]),
                    slot_id=r["slot_id"],
                    kiln_id=r["kiln_id"],
                    zone=r["zone"],
                    reason_code=r["reason_code"],
                    cullet_tonnage=Decimal(r["cullet_tonnage_dec"]),
                    abort_utc=r["abort_utc"],
                    operator_id=r["operator_id"],
                    epoch_id=r["epoch_id"],
                )
                for r in rows
            ]
        else:
            events = list(self._memory_aborts.get(kiln_id, []))
        return build_revocation_fence(kiln_id, events)

    def apply_fence(
        self,
        kiln_id: str,
        slots: Iterable[RibbonSlotEvent],
    ) -> Tuple[List[RibbonSlotEvent], List[RibbonSlotEvent]]:
        fence = self.load_fence(kiln_id)
        return filter_active_slots_against_fence(slots, fence)

    def reconcile_tonnage(
        self,
        kiln_id: str,
        slots: Iterable[RibbonSlotEvent],
    ) -> TombstoneLedgerSummary:
        fence = self.load_fence(kiln_id)
        return reconcile_tombstone_tonnage(kiln_id, slots, fence)
