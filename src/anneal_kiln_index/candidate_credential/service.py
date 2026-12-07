"""Public facade for candidate credential issuance, idempotent replay, and adjudication."""

from __future__ import annotations

import threading
from decimal import Decimal
from typing import Any, Dict, List, Optional

from anneal_kiln_index.core import (
    CredentialIssuanceRaceError,
    CredentialNotFoundError,
    InvalidPayloadError,
    LehrWalStore,
    QueryOrderConflictError,
    compute_config_hash,
)
from anneal_kiln_index.kiln_slot_seek.contracts import KilnSeekQuery
from anneal_kiln_index.anneal_journal.contracts import VoucherType

from .builder import (
    build_adjudication,
    build_candidate_credential,
    canonical_query_dict,
    reconstruct_query,
)
from .contracts import (
    CandidateCredential,
    CredentialAdjudication,
    CredentialIssueOutcome,
    SearchPipelineResult,
)


class CandidateCredentialService:
    """Issues version-pinned candidate credentials and records system adjudications in the ledger.

    Issuance serializes per kiln in-process and, more importantly, commits the credential only
    after a ``BEGIN IMMEDIATE`` revalidation of the pinned epoch pointer and the effective
    tombstone fence. Any collision with a concurrent abort/switch/rollback causes a fresh
    single-version recomputation and retry, so a persisted credential can never mix candidates
    and calibration scores from two schedule versions or contain an already-effective revocation.
    """

    MAX_ISSUANCE_ATTEMPTS = 6

    def __init__(
        self,
        store: LehrWalStore,
        *,
        epoch_ctl: Any,
        segment_service: Any,
        seek_service: Any,
        rank_service: Any,
        tombstone_service: Any,
    ) -> None:
        self._store = store
        self._epoch_ctl = epoch_ctl
        self._segment_service = segment_service
        self._seek_service = seek_service
        self._rank_service = rank_service
        self._tombstone_service = tombstone_service
        self._locks_guard = threading.Lock()
        self._kiln_locks: Dict[str, threading.Lock] = {}

    def _kiln_lock(self, kiln_id: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._kiln_locks.get(kiln_id)
            if lock is None:
                lock = threading.Lock()
                self._kiln_locks[kiln_id] = lock
            return lock

    # ------------------------------------------------------------------ pipeline
    def execute_search(
        self,
        kiln_id: str,
        query: KilnSeekQuery,
        strict_band_only: bool = False,
    ) -> SearchPipelineResult:
        """Run one consistent compile -> seek -> calibrate pipeline on the active version."""
        view = self._epoch_ctl.compile_active_view(kiln_id)
        seek_response = self._seek_service.seek(
            snapshot=view.snapshot,
            query=query,
            fence=view.fence,
            strict_band_only=strict_band_only,
        )
        rank_report = self._rank_service.rank_seek_candidates(seek_response.candidates)
        slot_seq_by_id = {slot.slot_id: int(slot.seq) for slot in view.slots}
        return SearchPipelineResult(
            epoch_id=view.pointer.active_epoch_id,
            epoch_version=int(view.pointer.epoch_version),
            config_hash=view.pointer.config_hash,
            snapshot_digest=view.snapshot.snapshot_digest,
            fence=view.fence,
            seek_response=seek_response,
            rank_report=rank_report,
            slot_seq_by_id=slot_seq_by_id,
        )

    # ----------------------------------------------------------------- issuance
    def issue_or_get(
        self,
        *,
        kiln_id: str,
        query: KilnSeekQuery,
        query_order_id: str,
        strict_band_only: bool = False,
        operator_id: str = "SCHEDULER_SYS",
    ) -> CredentialIssueOutcome:
        """Issue the credential for a query order, or return the existing one on retry."""
        order_id = str(query_order_id or "").strip()
        if not order_id:
            raise InvalidPayloadError(
                "query_order_id is required to issue a candidate credential",
                "ERR_MISSING_QUERY_ORDER_ID",
            )

        existing_row = self._store.get_candidate_credential(
            kiln_id, query_order_id=order_id
        )
        if existing_row is not None:
            credential = CandidateCredential.from_row(existing_row)
            self._assert_same_query(credential, query, strict_band_only)
            return CredentialIssueOutcome(credential=credential, execution=None, replayed=True)

        lock = self._kiln_lock(kiln_id)
        with lock:
            existing_row = self._store.get_candidate_credential(
                kiln_id, query_order_id=order_id
            )
            if existing_row is not None:
                credential = CandidateCredential.from_row(existing_row)
                self._assert_same_query(credential, query, strict_band_only)
                return CredentialIssueOutcome(
                    credential=credential, execution=None, replayed=True
                )

            last_race: Optional[CredentialIssuanceRaceError] = None
            for attempt in range(1, self.MAX_ISSUANCE_ATTEMPTS + 1):
                pipeline = self.execute_search(kiln_id, query, strict_band_only)
                credential = build_candidate_credential(
                    kiln_id=kiln_id,
                    query_order_id=order_id,
                    query=query,
                    strict_band_only=strict_band_only,
                    pipeline=pipeline,
                    issuance_guard={
                        "race_attempt": attempt,
                        "commit_revalidation": "BEGIN_IMMEDIATE_POINTER_AND_FENCE",
                        "operator_id": operator_id,
                    },
                )
                payload = self._credential_store_payload(credential)
                try:
                    inserted, row = self._store.insert_candidate_credential_if_absent(payload)
                except CredentialIssuanceRaceError as race:
                    last_race = race
                    # Collision with abort/switch/rollback: recompute one consistent version.
                    continue

                if not inserted and row is not None:
                    winner = CandidateCredential.from_row(row)
                    self._assert_same_query(winner, query, strict_band_only)
                    return CredentialIssueOutcome(
                        credential=winner, execution=pipeline, replayed=True
                    )

                self._write_ledger_voucher(credential)
                return CredentialIssueOutcome(
                    credential=credential, execution=pipeline, replayed=False
                )

        assert last_race is not None
        raise CredentialIssuanceRaceError(
            last_race.reason,
            "Credential issuance kept racing with concurrent epoch/fence changes after "
            f"{self.MAX_ISSUANCE_ATTEMPTS} attempts; retry the query order later",
            last_race.detail,
        )

    @staticmethod
    def _assert_same_query(
        credential: CandidateCredential,
        query: KilnSeekQuery,
        strict_band_only: bool,
    ) -> None:
        incoming_digest = compute_config_hash(canonical_query_dict(query, strict_band_only))
        if credential.query_digest != incoming_digest:
            raise QueryOrderConflictError(credential.kiln_id, credential.query_order_id)

    @staticmethod
    def _credential_store_payload(credential: CandidateCredential) -> Dict[str, Any]:
        return {
            "credential_id": credential.credential_id,
            "kiln_id": credential.kiln_id,
            "query_order_id": credential.query_order_id,
            "epoch_id": credential.epoch_id,
            "epoch_version": credential.epoch_version,
            "config_hash": credential.config_hash,
            "snapshot_digest": credential.snapshot_digest,
            "query_digest": credential.query_digest,
            "strict_band_only": bool(credential.query.get("strict_band_only", False)),
            "query": credential.query,
            "seek_status": credential.seek_status,
            "candidate_count": len(credential.candidates),
            "candidates": [c.to_storage_dict() for c in credential.candidates],
            "candidate_digest": credential.candidate_digest,
            "issuance_guard": credential.issuance_guard,
            "issued_at_utc": credential.issued_at_utc,
            "candidate_checks": [(c.slot_id, c.slot_seq) for c in credential.candidates],
        }

    def _write_ledger_voucher(self, credential: CandidateCredential) -> None:
        """Dual-write the credential into the existing anneal journal voucher ledger."""
        self._store.save_voucher(
            {
                "voucher_id": credential.credential_id,
                "kiln_id": credential.kiln_id,
                "voucher_type": VoucherType.CANDIDATE_CREDENTIAL.value,
                "epoch_id": credential.epoch_id,
                "epoch_version": credential.epoch_version,
                "config_hash": credential.config_hash,
                "total_tonnage_dec": str(Decimal("0.000")),
                "active_tonnage_dec": str(Decimal("0.000")),
                "tombstoned_tonnage_dec": str(Decimal("0.000")),
                "summary": credential.to_voucher_summary(),
                "created_at_utc": credential.issued_at_utc,
            }
        )

    # -------------------------------------------------------------- adjudication
    def adjudicate(
        self,
        *,
        kiln_id: str,
        credential_id: Optional[str] = None,
        query_order_id: Optional[str] = None,
    ) -> CredentialAdjudication:
        credential = self.get_credential(
            kiln_id, credential_id=credential_id, query_order_id=query_order_id
        )
        query, strict_band_only = reconstruct_query(credential.query)
        # Widen replay top-k so every frozen candidate can be reconciled even after rank shifts.
        replay_top_k = max(int(query.top_k), len(credential.candidates), 1)
        if replay_top_k != int(query.top_k):
            from dataclasses import replace

            query = replace(query, top_k=replay_top_k)

        pipeline = self.execute_search(kiln_id, query, strict_band_only)
        pointer = self._epoch_ctl.get_or_init_pointer(kiln_id)
        adjudication = build_adjudication(
            credential,
            current_pointer=pointer,
            pipeline=pipeline,
        )
        self._store.save_credential_adjudication(
            {
                "adjudication_id": adjudication.adjudication_id,
                "credential_id": adjudication.credential_id,
                "kiln_id": adjudication.kiln_id,
                "query_order_id": adjudication.query_order_id,
                "verdict": adjudication.verdict,
                "reuse_scope": adjudication.reuse_scope,
                "rule_codes": list(adjudication.rule_codes),
                "basis": adjudication.basis,
                "current_epoch_id": adjudication.current_epoch_id,
                "current_epoch_version": adjudication.current_epoch_version,
                "current_config_hash": adjudication.current_config_hash,
                "created_at_utc": adjudication.created_at_utc,
            }
        )
        self._write_adjudication_voucher(adjudication)
        return adjudication

    def _write_adjudication_voucher(self, adjudication: CredentialAdjudication) -> None:
        self._store.save_voucher(
            {
                "voucher_id": adjudication.adjudication_id,
                "kiln_id": adjudication.kiln_id,
                "voucher_type": VoucherType.CREDENTIAL_ADJUDICATION.value,
                "epoch_id": adjudication.current_epoch_id,
                "epoch_version": adjudication.current_epoch_version,
                "config_hash": adjudication.current_config_hash,
                "total_tonnage_dec": str(Decimal("0.000")),
                "active_tonnage_dec": str(Decimal("0.000")),
                "tombstoned_tonnage_dec": str(Decimal("0.000")),
                "summary": adjudication.to_voucher_summary(),
                "created_at_utc": adjudication.created_at_utc,
            }
        )

    # ------------------------------------------------------------------- reads
    def get_credential(
        self,
        kiln_id: str,
        *,
        credential_id: Optional[str] = None,
        query_order_id: Optional[str] = None,
    ) -> CandidateCredential:
        row = self._store.get_candidate_credential(
            kiln_id, credential_id=credential_id, query_order_id=query_order_id
        )
        if row is None:
            selector = credential_id or query_order_id or "<unspecified>"
            raise CredentialNotFoundError(kiln_id, selector)
        return CandidateCredential.from_row(row)

    def list_credentials(self, kiln_id: str) -> List[CandidateCredential]:
        return [CandidateCredential.from_row(row) for row in self._store.list_candidate_credentials(kiln_id)]

    def list_adjudications(
        self,
        kiln_id: str,
        credential_id: Optional[str] = None,
    ) -> List[CredentialAdjudication]:
        return [
            CredentialAdjudication.from_row(row)
            for row in self._store.list_credential_adjudications(kiln_id, credential_id)
        ]

    def get_credential_detail(
        self,
        kiln_id: str,
        *,
        credential_id: Optional[str] = None,
        query_order_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        credential = self.get_credential(
            kiln_id, credential_id=credential_id, query_order_id=query_order_id
        )
        adjudications = self.list_adjudications(kiln_id, credential.credential_id)
        return {
            "kiln_id": kiln_id,
            "credential": credential.to_dict(),
            "adjudication_count": len(adjudications),
            "latest_adjudication": adjudications[-1].to_dict() if adjudications else None,
            "adjudications": [a.to_dict() for a in adjudications],
        }
