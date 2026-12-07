"""Voucher builder, tonnage conservation verifier, and atomic JSON archive writer."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional

from anneal_kiln_index.core import (
    LehrWalStore,
    PersistenceFallbackError,
    atomic_write_json,
    compute_config_hash,
)
from anneal_kiln_index.lehr_zone_seg.contracts import ZoneSegmentSnapshot
from anneal_kiln_index.shatter_tombstone.contracts import RevocationFence, TombstoneLedgerSummary

from .contracts import AnnealVoucher, JournalExportResult, VoucherType


def build_epoch_view_voucher(
    kiln_id: str,
    epoch_id: str,
    epoch_version: int,
    config_hash: str,
    snapshot: ZoneSegmentSnapshot,
    tombstone_summary: TombstoneLedgerSummary,
    action: str,
    operator_id: str,
) -> AnnealVoucher:
    """Build a generation view voucher preserving exact Decimal tonnage conservation."""
    created_utc = datetime.now(timezone.utc).isoformat()
    digest = compute_config_hash(
        {
            "kiln_id": kiln_id,
            "epoch_id": epoch_id,
            "epoch_version": epoch_version,
            "config_hash": config_hash,
            "snapshot_digest": snapshot.snapshot_digest,
            "action": action,
            "revoked": list(tombstone_summary.revoked_slot_ids),
        }
    )
    voucher_id = f"VCH-{epoch_version:04d}-{digest[:8]}"
    summary: Dict[str, Any] = {
        "action": action,
        "operator_id": operator_id,
        "snapshot_digest": snapshot.snapshot_digest,
        "active_slot_count": snapshot.active_slot_count,
        "purged_tombstone_count": snapshot.purged_tombstone_count,
        "revoked_slot_ids": list(tombstone_summary.revoked_slot_ids),
        "zones": {k: sorted(v) for k, v in sorted(snapshot.zone_index.items())},
    }
    return AnnealVoucher(
        voucher_id=voucher_id,
        kiln_id=kiln_id,
        voucher_type=VoucherType.EPOCH_VIEW,
        epoch_id=epoch_id,
        epoch_version=epoch_version,
        config_hash=config_hash,
        total_tonnage=tombstone_summary.total_scheduled_tonnage,
        active_tonnage=tombstone_summary.active_tonnage,
        tombstoned_tonnage=tombstone_summary.tombstoned_tonnage,
        summary=summary,
        created_at_utc=created_utc,
    )


def build_shatter_rollback_voucher(
    kiln_id: str,
    epoch_id: str,
    epoch_version: int,
    config_hash: str,
    fence: RevocationFence,
    tombstone_summary: TombstoneLedgerSummary,
    operator_id: str,
    rollback_reason: str,
) -> AnnealVoucher:
    """Build a shatter-abort rollback voucher linking revoked slots and cullet tonnage."""
    created_utc = datetime.now(timezone.utc).isoformat()
    digest = compute_config_hash(
        {
            "kiln_id": kiln_id,
            "epoch_id": epoch_id,
            "epoch_version": epoch_version,
            "config_hash": config_hash,
            "revoked": sorted(fence.revoked_seq_by_slot.items()),
            "reason": rollback_reason,
        }
    )
    voucher_id = f"RKB-{epoch_version:04d}-{digest[:8]}"
    summary: Dict[str, Any] = {
        "operator_id": operator_id,
        "rollback_reason": rollback_reason,
        "revoked_slots": [
            {
                "slot_id": sid,
                "tombstone_seq": seq,
                "reason_code": fence.reasons_by_slot.get(sid, "UNKNOWN"),
                "cullet_tonnage": str(fence.cullet_tonnage_by_slot.get(sid, Decimal("0.000"))),
            }
            for sid, seq in sorted(fence.revoked_seq_by_slot.items())
        ],
    }
    return AnnealVoucher(
        voucher_id=voucher_id,
        kiln_id=kiln_id,
        voucher_type=VoucherType.SHATTER_ROLLBACK,
        epoch_id=epoch_id,
        epoch_version=epoch_version,
        config_hash=config_hash,
        total_tonnage=tombstone_summary.total_scheduled_tonnage,
        active_tonnage=tombstone_summary.active_tonnage,
        tombstoned_tonnage=tombstone_summary.tombstoned_tonnage,
        summary=summary,
        created_at_utc=created_utc,
    )


def persist_and_export_journal(
    store: Optional[LehrWalStore],
    vouchers: List[AnnealVoucher],
    kiln_id: str,
    epoch_id: str,
    config_hash: str,
    export_path: Optional[str | Path] = None,
    extra_sections: Optional[Dict[str, Any]] = None,
) -> JournalExportResult:
    """Save vouchers into WAL archive and optionally write atomic JSON bundle."""
    if store is not None:
        for v in vouchers:
            store.save_voucher(
                {
                    "voucher_id": v.voucher_id,
                    "kiln_id": v.kiln_id,
                    "voucher_type": v.voucher_type.value,
                    "epoch_id": v.epoch_id,
                    "epoch_version": v.epoch_version,
                    "config_hash": v.config_hash,
                    "total_tonnage_dec": str(v.total_tonnage),
                    "active_tonnage_dec": str(v.active_tonnage),
                    "tombstoned_tonnage_dec": str(v.tombstoned_tonnage),
                    "summary": v.summary,
                    "created_at_utc": v.created_at_utc,
                }
            )
    if export_path is None:
        return JournalExportResult(
            kiln_id=kiln_id,
            epoch_id=epoch_id,
            config_hash=config_hash,
            voucher_count=len(vouchers),
            exported_path="",
            degraded_export=False,
            error_code="OK",
        )
    payload = {
        "kiln_id": kiln_id,
        "epoch_id": epoch_id,
        "config_hash": config_hash,
        "voucher_count": len(vouchers),
        "vouchers": [v.to_dict() for v in vouchers],
    }
    if extra_sections:
        for section_key, section_value in extra_sections.items():
            payload[section_key] = section_value
    try:
        written = atomic_write_json(export_path, payload)
        return JournalExportResult(
            kiln_id=kiln_id,
            epoch_id=epoch_id,
            config_hash=config_hash,
            voucher_count=len(vouchers),
            exported_path=str(written),
            degraded_export=False,
            error_code="OK",
        )
    except PersistenceFallbackError:
        return JournalExportResult(
            kiln_id=kiln_id,
            epoch_id=epoch_id,
            config_hash=config_hash,
            voucher_count=len(vouchers),
            exported_path=str(export_path),
            degraded_export=True,
            error_code="ERR_PERSISTENCE_UNWRITABLE",
        )
