"""Tombstone event parsing, monotonic fence construction, and resurrection guards."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, Iterable, List, Optional, Tuple

from anneal_kiln_index.core import InvalidPayloadError
from anneal_kiln_index.ribbon_delta_in.contracts import RibbonSlotEvent, VALID_LEHR_ZONES

from .contracts import (
    RevocationFence,
    ShatterAbortEvent,
    TombstoneLedgerSummary,
    VALID_ABORT_REASONS,
)


def parse_shatter_abort_event(
    raw: Dict[str, Any],
    allowed_reasons: Tuple[str, ...] = VALID_ABORT_REASONS,
) -> ShatterAbortEvent:
    """Validate a raw glass-breakage or roller-jam abort payload."""
    if not isinstance(raw, dict):
        raise InvalidPayloadError("Abort payload must be a JSON object")
    required = ("tombstone_seq", "slot_id", "kiln_id", "zone", "reason_code", "cullet_tonnage", "abort_utc", "operator_id")
    for key in required:
        if key not in raw:
            raise InvalidPayloadError(f"Missing abort field '{key}'", "ERR_MISSING_ABORT_FIELD")

    tomb_seq = raw["tombstone_seq"]
    if not isinstance(tomb_seq, int) or isinstance(tomb_seq, bool) or tomb_seq < 1:
        raise InvalidPayloadError(f"tombstone_seq must be positive int, got {tomb_seq!r}", "ERR_INVALID_TOMBSTONE_SEQ")

    slot_id = str(raw["slot_id"]).strip()
    kiln_id = str(raw["kiln_id"]).strip()
    operator_id = str(raw["operator_id"]).strip()
    if not slot_id or not kiln_id or not operator_id:
        raise InvalidPayloadError("slot_id, kiln_id, and operator_id must be non-empty", "ERR_EMPTY_IDENTIFIER")

    zone = str(raw["zone"]).strip().upper()
    if zone not in VALID_LEHR_ZONES:
        raise InvalidPayloadError(f"Invalid kiln zone '{zone}'", "ERR_INVALID_ZONE")

    reason_code = str(raw["reason_code"]).strip().upper()
    if reason_code not in allowed_reasons:
        raise InvalidPayloadError(
            f"Unsupported abort reason '{reason_code}', expected one of {allowed_reasons}",
            "ERR_INVALID_ABORT_REASON",
        )

    try:
        cullet_tonnage = Decimal(str(raw["cullet_tonnage"])).quantize(Decimal("0.001"))
    except (InvalidOperation, ValueError) as exc:
        raise InvalidPayloadError(f"Invalid cullet_tonnage '{raw['cullet_tonnage']}'", "ERR_INVALID_TONNAGE") from exc
    if cullet_tonnage < Decimal("0.000"):
        raise InvalidPayloadError("cullet_tonnage cannot be negative", "ERR_INVALID_TONNAGE")

    abort_raw = str(raw["abort_utc"]).strip()
    iso_check = abort_raw[:-1] + "+00:00" if abort_raw.endswith(("Z", "z")) else abort_raw
    try:
        dt = datetime.fromisoformat(iso_check)
    except ValueError as exc:
        raise InvalidPayloadError(f"Invalid abort_utc timestamp '{abort_raw}'", "ERR_INVALID_TIMESTAMP") from exc
    if dt.tzinfo is None:
        raise InvalidPayloadError("abort_utc must include timezone offset", "ERR_NAIVE_TIMESTAMP")

    return ShatterAbortEvent(
        tombstone_seq=tomb_seq,
        slot_id=slot_id,
        kiln_id=kiln_id,
        zone=zone,
        reason_code=reason_code,
        cullet_tonnage=cullet_tonnage,
        abort_utc=abort_raw,
        operator_id=operator_id,
        epoch_id=str(raw.get("epoch_id", "epoch-0")),
    )


def build_revocation_fence(kiln_id: str, aborts: Iterable[ShatterAbortEvent]) -> RevocationFence:
    """Collapse abort events into a monotonic non-resurrection fence keyed by slot_id."""
    seq_map: Dict[str, int] = {}
    reason_map: Dict[str, str] = {}
    tonnage_map: Dict[str, Decimal] = {}
    for ev in aborts:
        if ev.kiln_id != kiln_id:
            continue
        prev_seq = seq_map.get(ev.slot_id, -1)
        if ev.tombstone_seq >= prev_seq:
            seq_map[ev.slot_id] = ev.tombstone_seq
            reason_map[ev.slot_id] = ev.reason_code
            tonnage_map[ev.slot_id] = ev.cullet_tonnage
    return RevocationFence(
        kiln_id=kiln_id,
        revoked_seq_by_slot=seq_map,
        reasons_by_slot=reason_map,
        cullet_tonnage_by_slot=tonnage_map,
    )


def filter_active_slots_against_fence(
    slots: Iterable[RibbonSlotEvent],
    fence: RevocationFence,
) -> Tuple[List[RibbonSlotEvent], List[RibbonSlotEvent]]:
    """Partition slots into (surviving_active, blocked_tombstoned) preserving strict non-resurrection."""
    surviving: List[RibbonSlotEvent] = []
    blocked: List[RibbonSlotEvent] = []
    for slot in slots:
        if slot.op == "REVOKE" or fence.is_revoked(slot.slot_id, slot.seq):
            blocked.append(slot)
        else:
            surviving.append(slot)
    return surviving, blocked


def reconcile_tombstone_tonnage(
    kiln_id: str,
    slots: Iterable[RibbonSlotEvent],
    fence: RevocationFence,
    recorded_aborts: Optional[int] = None,
) -> TombstoneLedgerSummary:
    """Compute exact Decimal tonnage conservation across active and tombstoned slots."""
    slot_list = list(slots)
    surviving, blocked = filter_active_slots_against_fence(slot_list, fence)
    total_sched = sum((s.tonnage for s in slot_list), Decimal("0.000"))
    active_ton = sum((s.tonnage for s in surviving), Decimal("0.000"))
    tomb_ton = sum((s.tonnage for s in blocked), Decimal("0.000"))
    return TombstoneLedgerSummary(
        kiln_id=kiln_id,
        recorded_aborts=recorded_aborts if recorded_aborts is not None else fence.revoked_count,
        blocked_resurrections=len(blocked),
        total_scheduled_tonnage=total_sched,
        active_tonnage=active_ton,
        tombstoned_tonnage=tomb_ton,
        revoked_slot_ids=tuple(sorted(fence.revoked_seq_by_slot.keys())),
    )
