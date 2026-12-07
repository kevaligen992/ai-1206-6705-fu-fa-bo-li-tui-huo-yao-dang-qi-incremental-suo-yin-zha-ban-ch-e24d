"""Public service facade for generation view vouchers, rollback journals, and cache-bound queries."""

from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from anneal_kiln_index.core import EpochCacheRegistry, LehrWalStore, compute_config_hash
from anneal_kiln_index.candidate_credential.contracts import (
    CandidateCredential,
    CredentialAdjudication,
)
from anneal_kiln_index.lehr_zone_seg.contracts import ZoneSegmentSnapshot
from anneal_kiln_index.shatter_tombstone.contracts import RevocationFence, TombstoneLedgerSummary

from .contracts import AnnealVoucher, JournalExportResult, VoucherType
from .voucher_archive import (
    build_epoch_view_voucher,
    build_shatter_rollback_voucher,
    persist_and_export_journal,
)


class AnnealJournalService:
    """Manages config-hash-bound generation views and shatter-abort rollback vouchers."""

    CACHE_NAMESPACE = "anneal_journal"

    def __init__(
        self,
        store: Optional[LehrWalStore] = None,
        cache_registry: Optional[EpochCacheRegistry] = None,
    ) -> None:
        self._store = store
        self._cache = cache_registry or EpochCacheRegistry()
        self._memory_vouchers: Dict[str, List[AnnealVoucher]] = {}
        self._cached_views: Dict[str, Dict[str, Any]] = {}
        self._cache.register_hook(self.CACHE_NAMESPACE, self._on_epoch_invalidated)

    def _on_epoch_invalidated(self, new_epoch_id: str, new_config_hash: str) -> None:
        stale = [
            k
            for k, view in self._cached_views.items()
            if view.get("epoch_id") != new_epoch_id or view.get("config_hash") != new_config_hash
        ]
        for k in stale:
            self._cached_views.pop(k, None)

    def invalidate_cache(self, new_epoch_id: str, new_config_hash: str) -> None:
        self._on_epoch_invalidated(new_epoch_id, new_config_hash)

    def record_epoch_view(
        self,
        kiln_id: str,
        epoch_id: str,
        epoch_version: int,
        config_hash: str,
        snapshot: ZoneSegmentSnapshot,
        tombstone_summary: TombstoneLedgerSummary,
        action: str = "SWITCH",
        operator_id: str = "SCHEDULER_SYS",
        export_path: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        voucher = build_epoch_view_voucher(
            kiln_id=kiln_id,
            epoch_id=epoch_id,
            epoch_version=epoch_version,
            config_hash=config_hash,
            snapshot=snapshot,
            tombstone_summary=tombstone_summary,
            action=action,
            operator_id=operator_id,
        )
        self._memory_vouchers.setdefault(kiln_id, []).append(voucher)
        export_res = persist_and_export_journal(
            store=self._store,
            vouchers=[voucher],
            kiln_id=kiln_id,
            epoch_id=epoch_id,
            config_hash=config_hash,
            export_path=export_path,
        )
        return {
            "voucher": voucher.to_dict(),
            "export": export_res.to_dict(),
        }

    def record_shatter_rollback(
        self,
        kiln_id: str,
        epoch_id: str,
        epoch_version: int,
        config_hash: str,
        fence: RevocationFence,
        tombstone_summary: TombstoneLedgerSummary,
        operator_id: str,
        rollback_reason: str,
        export_path: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        voucher = build_shatter_rollback_voucher(
            kiln_id=kiln_id,
            epoch_id=epoch_id,
            epoch_version=epoch_version,
            config_hash=config_hash,
            fence=fence,
            tombstone_summary=tombstone_summary,
            operator_id=operator_id,
            rollback_reason=rollback_reason,
        )
        self._memory_vouchers.setdefault(kiln_id, []).append(voucher)
        export_res = persist_and_export_journal(
            store=self._store,
            vouchers=[voucher],
            kiln_id=kiln_id,
            epoch_id=epoch_id,
            config_hash=config_hash,
            export_path=export_path,
        )
        return {
            "voucher": voucher.to_dict(),
            "export": export_res.to_dict(),
        }

    def get_journal_view(
        self,
        kiln_id: str,
        epoch_id: str,
        config_hash: str,
    ) -> Dict[str, Any]:
        upstream_digest = compute_config_hash({"kiln_id": kiln_id, "epoch_id": epoch_id})
        cached = self._cache.get(
            namespace=self.CACHE_NAMESPACE,
            epoch_id=epoch_id,
            config_hash=config_hash,
            upstream_digest=upstream_digest,
        )
        if cached is not None:
            view = {**cached, "cache_hit": True}
        else:
            vouchers = self.list_vouchers(kiln_id)
            view = {
                "kiln_id": kiln_id,
                "epoch_id": epoch_id,
                "config_hash": config_hash,
                "voucher_count": len(vouchers),
                "vouchers": [v.to_dict() for v in vouchers],
                "cache_hit": False,
            }
            self._cache.put(self.CACHE_NAMESPACE, epoch_id, config_hash, upstream_digest, view)
            self._cached_views[kiln_id] = view
        # Ledger contents grow within an epoch (candidate credentials and adjudications are
        # appended after the view may first have been cached), so refresh the dynamic sections
        # on every read while keeping the config-hash cache-hit semantics.
        vouchers = self.list_vouchers(kiln_id)
        view["voucher_count"] = len(vouchers)
        view["vouchers"] = [v.to_dict() for v in vouchers]
        view["candidate_credentials"] = [c.to_dict() for c in self.list_candidate_credentials(kiln_id)]
        view["credential_adjudications"] = [
            a.to_dict() for a in self.list_credential_adjudications(kiln_id)
        ]
        view["candidate_credential_count"] = len(view["candidate_credentials"])
        view["credential_adjudication_count"] = len(view["credential_adjudications"])
        return view

    def list_candidate_credentials(self, kiln_id: str) -> List[CandidateCredential]:
        """Read candidate credentials recorded in the ledger (empty in memory-only mode)."""
        if self._store is None:
            return []
        return [CandidateCredential.from_row(row) for row in self._store.list_candidate_credentials(kiln_id)]

    def list_credential_adjudications(self, kiln_id: str) -> List[CredentialAdjudication]:
        """Read credential adjudication basis records from the ledger."""
        if self._store is None:
            return []
        return [
            CredentialAdjudication.from_row(row)
            for row in self._store.list_credential_adjudications(kiln_id)
        ]

    def list_vouchers(self, kiln_id: str) -> List[AnnealVoucher]:
        if self._store is None:
            return list(self._memory_vouchers.get(kiln_id, []))
        rows = self._store.list_vouchers(kiln_id)
        result: List[AnnealVoucher] = []
        for r in rows:
            result.append(
                AnnealVoucher(
                    voucher_id=r["voucher_id"],
                    kiln_id=r["kiln_id"],
                    voucher_type=VoucherType(r["voucher_type"]),
                    epoch_id=r["epoch_id"],
                    epoch_version=int(r["epoch_version"]),
                    config_hash=r["config_hash"],
                    total_tonnage=Decimal(r["total_tonnage_dec"]),
                    active_tonnage=Decimal(r["active_tonnage_dec"]),
                    tombstoned_tonnage=Decimal(r["tombstoned_tonnage_dec"]),
                    summary=json.loads(r["summary_json"]),
                    created_at_utc=r["created_at_utc"],
                )
            )
        return result

    def export_all_atomic(
        self,
        kiln_id: str,
        epoch_id: str,
        config_hash: str,
        export_path: str | Path,
    ) -> JournalExportResult:
        vouchers = self.list_vouchers(kiln_id)
        credential_sections = {
            "candidate_credentials": [c.to_dict() for c in self.list_candidate_credentials(kiln_id)],
            "credential_adjudications": [
                a.to_dict() for a in self.list_credential_adjudications(kiln_id)
            ],
        }
        return persist_and_export_journal(
            store=None,
            vouchers=vouchers,
            kiln_id=kiln_id,
            epoch_id=epoch_id,
            config_hash=config_hash,
            export_path=export_path,
            extra_sections=credential_sections,
        )
