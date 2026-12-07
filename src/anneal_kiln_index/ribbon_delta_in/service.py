"""Public facade service for float-glass ribbon annealing delta ingestion."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Dict, List, Optional, Sequence

from anneal_kiln_index.core import InvalidPayloadError, LehrWalStore

from .contracts import BatchIngestReport, HalfOpenUtcWindow, RibbonSlotEvent, ZoneTonnageQuota
from .delta_parser import (
    allocate_zone_tonnage_largest_remainder,
    build_half_open_window,
    deduplicate_monotonic_events,
    parse_ribbon_slot_event,
    parse_utc_timestamp,
    partition_tonnage_by_windows,
)


class RibbonDeltaService:
    """Service coordinating ribbon slot delta validation, deduplication, and WAL staging."""

    def __init__(self, store: Optional[LehrWalStore] = None) -> None:
        self._store = store

    def ingest_batch(
        self,
        kiln_id: str,
        raw_deltas: Sequence[Dict[str, Any]],
        epoch_id: str = "epoch-0",
        strict: bool = True,
    ) -> BatchIngestReport:
        if not isinstance(raw_deltas, list):
            raise InvalidPayloadError("Field 'deltas' must be a JSON array", "ERR_INVALID_DELTAS")
        existing_seq: Dict[str, int] = {}
        if self._store is not None:
            for row in self._store.list_slot_records(kiln_id):
                existing_seq[row["slot_id"]] = int(row["seq"])

        parsed: List[RibbonSlotEvent] = []
        rejected: List[Dict[str, str]] = []
        for idx, raw in enumerate(raw_deltas):
            try:
                ev = parse_ribbon_slot_event(raw)
                if ev.kiln_id != kiln_id:
                    raise InvalidPayloadError(
                        f"Delta slot {ev.slot_id} belongs to kiln={ev.kiln_id}, expected {kiln_id}",
                        "ERR_KILN_MISMATCH",
                    )
                parsed.append(ev)
            except Exception as exc:
                if strict:
                    raise
                rejected.append({"index": str(idx), "reason": str(exc)})

        deduped, dropped = deduplicate_monotonic_events(parsed, existing_seq_by_slot=existing_seq)
        persisted: List[RibbonSlotEvent] = []
        for ev in deduped:
            if self._store is not None:
                written = self._store.upsert_slot_record(ev.to_storage_dict(), epoch_id=epoch_id)
                if not written:
                    dropped += 1
                    continue
            persisted.append(ev)

        total_tonnage = sum((e.tonnage for e in persisted), Decimal("0.000"))
        max_seq = max((e.seq for e in persisted), default=max(existing_seq.values(), default=0))
        return BatchIngestReport(
            kiln_id=kiln_id,
            accepted_count=len(persisted),
            dedup_dropped_count=dropped,
            rejected_count=len(rejected),
            total_tonnage=total_tonnage,
            max_seq=max_seq,
            accepted_slots=tuple(persisted),
            rejected_reasons=tuple(rejected),
        )

    def normalize_window(self, start_raw: str, end_raw: str) -> HalfOpenUtcWindow:
        return build_half_open_window(start_raw, end_raw)

    def parse_timestamp_utc(self, raw_ts: str) -> int:
        ts, _ = parse_utc_timestamp(raw_ts)
        return ts

    def partition_schedule_tonnage(
        self,
        events: Sequence[RibbonSlotEvent],
        windows: Sequence[HalfOpenUtcWindow],
    ) -> List[Decimal]:
        return partition_tonnage_by_windows(events, windows)

    def split_zone_quota(
        self,
        total_tonnage: Decimal,
        zone_shares_bp: Dict[str, int],
    ) -> List[ZoneTonnageQuota]:
        return allocate_zone_tonnage_largest_remainder(total_tonnage, zone_shares_bp)
