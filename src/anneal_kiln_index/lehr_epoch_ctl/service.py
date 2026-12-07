"""Public service facade for atomic epoch switching, shatter rollback, and cache invalidation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from anneal_kiln_index.anneal_journal.service import AnnealJournalService
from anneal_kiln_index.core import EpochCacheRegistry, InvalidPayloadError, LehrWalStore
from anneal_kiln_index.kiln_slot_seek.service import KilnSlotSeekService
from anneal_kiln_index.lehr_zone_seg.contracts import ZoneSegmentSnapshot
from anneal_kiln_index.lehr_zone_seg.service import LehrZoneSegmentService
from anneal_kiln_index.shatter_tombstone.service import ShatterTombstoneService

from .contracts import ActiveScheduleView, EpochPointerState, EpochTransitionResult, StageDagReport
from .epoch_fsm import (
    DEFAULT_STAGE_EDGES,
    compute_epoch_config_hash,
    hydrate_slots_from_wal,
    row_to_pointer_state,
    validate_stage_dag_iterative,
)


class LehrEpochControlService:
    """Coordinates SQLite WAL optimistic epoch transitions and cross-module cache invalidation."""

    PROPAGATED_MODULES: Tuple[str, ...] = (
        "lehr_zone_seg",
        "kiln_slot_seek",
        "anneal_journal",
    )

    def __init__(
        self,
        store: LehrWalStore,
        cache_registry: EpochCacheRegistry,
        segment_service: LehrZoneSegmentService,
        seek_service: KilnSlotSeekService,
        tombstone_service: ShatterTombstoneService,
        journal_service: AnnealJournalService,
        zone_policy: Optional[Dict[str, Any]] = None,
        cal_policy: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._store = store
        self._cache = cache_registry
        self._segment_service = segment_service
        self._seek_service = seek_service
        self._tombstone_service = tombstone_service
        self._journal_service = journal_service
        self._zone_policy: Dict[str, Any] = dict(zone_policy or {})
        self._cal_policy: Dict[str, Any] = dict(cal_policy or {})

    def validate_pipeline_dag(self, custom_edges: Optional[Dict[str, Sequence[str]]] = None) -> StageDagReport:
        return validate_stage_dag_iterative(custom_edges or DEFAULT_STAGE_EDGES)

    def get_or_init_pointer(self, kiln_id: str) -> EpochPointerState:
        init_hash = compute_epoch_config_hash(self._zone_policy, self._cal_policy, "epoch-0")
        row = self._store.ensure_epoch(kiln_id, init_hash)
        state = row_to_pointer_state(row)
        if self._cache.active_epoch_id != state.active_epoch_id or self._cache.active_config_hash != state.config_hash:
            self._propagate_invalidation(state.active_epoch_id, state.config_hash)
        return state

    def update_policies(
        self,
        kiln_id: str,
        zone_policy: Optional[Dict[str, Any]] = None,
        cal_policy: Optional[Dict[str, Any]] = None,
        expected_version: Optional[int] = None,
        operator_id: str = "POLICY_ADMIN",
    ) -> EpochTransitionResult:
        current = self.get_or_init_pointer(kiln_id)
        if zone_policy is not None:
            self._zone_policy = dict(zone_policy)
        if cal_policy is not None:
            self._cal_policy = dict(cal_policy)
        ver = current.epoch_version if expected_version is None else expected_version
        return self.switch_epoch(
            kiln_id=kiln_id,
            target_epoch_id=current.active_epoch_id,
            expected_version=ver,
            operator_id=operator_id,
            action="POLICY_REFRESH",
        )

    def _propagate_invalidation(self, new_epoch_id: str, new_config_hash: str) -> Dict[str, int]:
        evicted = self._cache.propagate_invalidation(
            new_epoch_id=new_epoch_id,
            new_config_hash=new_config_hash,
            namespaces=list(self.PROPAGATED_MODULES),
        )
        self._segment_service.invalidate_cache(new_epoch_id, new_config_hash)
        self._seek_service.invalidate_cache(new_epoch_id, new_config_hash)
        self._journal_service.invalidate_cache(new_epoch_id, new_config_hash)
        return evicted

    def compile_active_view(self, kiln_id: str) -> ActiveScheduleView:
        """Compile one consistent ``(pointer, slots, fence, snapshot)`` schedule view."""
        pointer = self.get_or_init_pointer(kiln_id)
        slots = tuple(hydrate_slots_from_wal(self._store, kiln_id))
        fence = self._tombstone_service.load_fence(kiln_id)
        snapshot = self._segment_service.compile_segment(
            kiln_id=kiln_id,
            epoch_id=pointer.active_epoch_id,
            config_hash=pointer.config_hash,
            slots=slots,
            fence=fence,
        )
        return ActiveScheduleView(pointer=pointer, slots=slots, fence=fence, snapshot=snapshot)

    def compile_active_snapshot(self, kiln_id: str) -> ZoneSegmentSnapshot:
        return self.compile_active_view(kiln_id).snapshot

    def switch_epoch(
        self,
        kiln_id: str,
        target_epoch_id: str,
        expected_version: int,
        operator_id: str = "SCHEDULER_OP",
        action: str = "SWITCH",
        export_path: Optional[str | Path] = None,
    ) -> EpochTransitionResult:
        if not target_epoch_id or not target_epoch_id.strip():
            raise InvalidPayloadError("target_epoch_id must be non-empty", "ERR_INVALID_EPOCH_ID")
        self.get_or_init_pointer(kiln_id)
        new_hash = compute_epoch_config_hash(self._zone_policy, self._cal_policy, target_epoch_id)
        updated_row = self._store.compare_and_swap_epoch(
            kiln_id=kiln_id,
            target_epoch_id=target_epoch_id,
            expected_version=expected_version,
            new_config_hash=new_hash,
            action=action,
            operator_id=operator_id,
            metadata={"target_epoch_id": target_epoch_id},
        )
        pointer = row_to_pointer_state(updated_row)
        evicted = self._propagate_invalidation(pointer.active_epoch_id, pointer.config_hash)

        slots = hydrate_slots_from_wal(self._store, kiln_id)
        fence = self._tombstone_service.load_fence(kiln_id)
        snapshot = self._segment_service.compile_segment(
            kiln_id=kiln_id,
            epoch_id=pointer.active_epoch_id,
            config_hash=pointer.config_hash,
            slots=slots,
            fence=fence,
        )
        tomb_summary = self._tombstone_service.reconcile_tonnage(kiln_id, slots)
        journal_res = self._journal_service.record_epoch_view(
            kiln_id=kiln_id,
            epoch_id=pointer.active_epoch_id,
            epoch_version=pointer.epoch_version,
            config_hash=pointer.config_hash,
            snapshot=snapshot,
            tombstone_summary=tomb_summary,
            action=action,
            operator_id=operator_id,
            export_path=export_path,
        )
        return EpochTransitionResult(
            action=action,
            pointer=pointer,
            invalidated_modules=self.PROPAGATED_MODULES,
            evicted_cache_counts=evicted,
            active_slot_count=snapshot.active_slot_count,
            purged_tombstone_count=snapshot.purged_tombstone_count,
            voucher_id=journal_res["voucher"]["voucher_id"],
        )

    def rollback_epoch(
        self,
        kiln_id: str,
        expected_version: int,
        operator_id: str,
        rollback_reason: str = "SHATTER_EMERGENCY_ROLLBACK",
        target_epoch_id: Optional[str] = None,
        export_path: Optional[str | Path] = None,
    ) -> EpochTransitionResult:
        current = self.get_or_init_pointer(kiln_id)
        resolved_target = target_epoch_id or current.previous_epoch_id or "epoch-0"
        new_hash = compute_epoch_config_hash(self._zone_policy, self._cal_policy, resolved_target)
        updated_row = self._store.compare_and_swap_epoch(
            kiln_id=kiln_id,
            target_epoch_id=resolved_target,
            expected_version=expected_version,
            new_config_hash=new_hash,
            action="ROLLBACK",
            operator_id=operator_id,
            metadata={"rollback_reason": rollback_reason, "resolved_target": resolved_target},
        )
        pointer = row_to_pointer_state(updated_row)
        evicted = self._propagate_invalidation(pointer.active_epoch_id, pointer.config_hash)

        slots = hydrate_slots_from_wal(self._store, kiln_id)
        fence = self._tombstone_service.load_fence(kiln_id)
        # Tombstone fence strictly remains enforced even after rolling back to earlier epoch
        snapshot = self._segment_service.compile_segment(
            kiln_id=kiln_id,
            epoch_id=pointer.active_epoch_id,
            config_hash=pointer.config_hash,
            slots=slots,
            fence=fence,
        )
        tomb_summary = self._tombstone_service.reconcile_tonnage(kiln_id, slots)
        journal_res = self._journal_service.record_shatter_rollback(
            kiln_id=kiln_id,
            epoch_id=pointer.active_epoch_id,
            epoch_version=pointer.epoch_version,
            config_hash=pointer.config_hash,
            fence=fence,
            tombstone_summary=tomb_summary,
            operator_id=operator_id,
            rollback_reason=rollback_reason,
            export_path=export_path,
        )
        return EpochTransitionResult(
            action="ROLLBACK",
            pointer=pointer,
            invalidated_modules=self.PROPAGATED_MODULES,
            evicted_cache_counts=evicted,
            active_slot_count=snapshot.active_slot_count,
            purged_tombstone_count=snapshot.purged_tombstone_count,
            voucher_id=journal_res["voucher"]["voucher_id"],
        )
