"""Contracts for scheduler-referenced candidate credentials and system adjudications.

A :class:`CandidateCredential` is an immutable ledger receipt for one search *query order*
(``query_order_id``). It freezes, from a single schedule version, the fused candidate set
together with its RRF retrieval scores and calibrated scores. A
:class:`CredentialAdjudication` records the system's ruling on how far the original search
result may still be reused after later aborts, switches, or rollbacks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional, Tuple


class CredentialVerdict(str, Enum):
    """System adjudication verdict for a frozen candidate credential."""

    REUSABLE_AS_IS = "REUSABLE_AS_IS"
    """Pinned version unchanged, every candidate still effective, scores stable: cite directly."""

    REUSABLE_RECALIBRATED = "REUSABLE_RECALIBRATED"
    """All candidates alive but frozen calibration scores drifted after pool composition changes;
    reuse the candidate shortlist with the adjudication's recomputed scores."""

    PARTIALLY_REUSABLE = "PARTIALLY_REUSABLE"
    """Some credential candidates were effectively revoked after issuance; only survivors may be
    cited, with recomputed scores where drift occurred."""

    NOT_REUSABLE = "NOT_REUSABLE"
    """No candidate remains referenceable (empty credential or all candidates revoked)."""

    VERSION_SUPERSEDED = "VERSION_SUPERSEDED"
    """The active schedule pointer moved (switch/rollback/policy refresh); the credential is a
    pinned-version audit record only and current scheduling must issue a new credential."""


class ReuseScope(str, Enum):
    """Where the original search result is allowed to be used."""

    CURRENT_SHIFT_DIRECT = "CURRENT_SHIFT_DIRECT"
    CURRENT_SHIFT_WITH_RECOMPUTED_SCORES = "CURRENT_SHIFT_WITH_RECOMPUTED_SCORES"
    CURRENT_SHIFT_SURVIVORS_ONLY = "CURRENT_SHIFT_SURVIVORS_ONLY"
    NONE = "NONE"
    AUDIT_PINNED_VERSION_ONLY = "AUDIT_PINNED_VERSION_ONLY"


# Stable adjudication rule codes persisted in the ledger basis for audit and filtering.
RULE_VERSION_PIN_MATCH = "CREDENTIAL_VERSION_PIN_MATCH"
RULE_VERSION_SUPERSEDED = "CREDENTIAL_VERSION_SUPERSEDED"
RULE_CANDIDATE_REVOKED_AFTER_ISSUE = "CREDENTIAL_CANDIDATE_REVOKED_AFTER_ISSUE"
RULE_CALIBRATION_SCORE_STABLE = "CREDENTIAL_CALIBRATION_SCORES_STABLE"
RULE_CALIBRATION_SCORE_DRIFT = "CREDENTIAL_CALIBRATION_SCORES_DRIFT"
RULE_ALL_CANDIDATES_REVOKED = "CREDENTIAL_ALL_CANDIDATES_REVOKED"
RULE_NO_CANDIDATES_AT_ISSUANCE = "CREDENTIAL_NO_CANDIDATES_AT_ISSUANCE"
RULE_RECOMPUTED_ON_CURRENT_STATE = "CREDENTIAL_RECOMPUTED_ON_CURRENT_STATE"
RULE_FENCE_REVALIDATED_AT_COMMIT = "CREDENTIAL_FENCE_REVALIDATED_AT_COMMIT"

#: Absolute calibration-score delta considered material drift (matches spec numeric tolerance).
SCORE_DRIFT_EPS = 1e-9


@dataclass(frozen=True)
class CredentialCandidate:
    """One frozen candidate carrying both retrieval (RRF) and calibration score snapshots."""

    slot_id: str
    slot_seq: int
    zone: str
    calibrated_rank: int
    seek_rank: int
    rrf_score: float
    lexical_rank: int
    thermal_rank: int
    calibration_score: float
    prime_confidence: float
    calibrated_probs: Tuple[float, ...]
    free_energy: float
    mahalanobis_dist: float
    ood_rejected: bool
    decision_code: str

    def to_dict(self) -> Dict[str, Any]:
        """Presentation dict with the same rounding conventions as the search response."""
        return {
            "slot_id": self.slot_id,
            "slot_seq": self.slot_seq,
            "zone": self.zone,
            "calibrated_rank": self.calibrated_rank,
            "seek_rank": self.seek_rank,
            "rrf_score": round(self.rrf_score, 8),
            "lexical_rank": self.lexical_rank,
            "thermal_rank": self.thermal_rank,
            "calibration_score": round(self.calibration_score, 9),
            "prime_confidence": round(self.prime_confidence, 9),
            "calibrated_probs": [round(p, 9) for p in self.calibrated_probs],
            "free_energy": round(self.free_energy, 9),
            "mahalanobis_dist": round(self.mahalanobis_dist, 9),
            "ood_rejected": self.ood_rejected,
            "decision_code": self.decision_code,
        }

    def to_storage_dict(self) -> Dict[str, Any]:
        """Full-precision dict used for ledger persistence and drift reconciliation."""
        return {
            "slot_id": self.slot_id,
            "slot_seq": self.slot_seq,
            "zone": self.zone,
            "calibrated_rank": self.calibrated_rank,
            "seek_rank": self.seek_rank,
            "rrf_score": self.rrf_score,
            "lexical_rank": self.lexical_rank,
            "thermal_rank": self.thermal_rank,
            "calibration_score": self.calibration_score,
            "prime_confidence": self.prime_confidence,
            "calibrated_probs": list(self.calibrated_probs),
            "free_energy": self.free_energy,
            "mahalanobis_dist": self.mahalanobis_dist,
            "ood_rejected": self.ood_rejected,
            "decision_code": self.decision_code,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CredentialCandidate":
        return cls(
            slot_id=str(data["slot_id"]),
            slot_seq=int(data.get("slot_seq", 0)),
            zone=str(data["zone"]),
            calibrated_rank=int(data.get("calibrated_rank", 0)),
            seek_rank=int(data.get("seek_rank", 0)),
            rrf_score=float(data["rrf_score"]),
            lexical_rank=int(data.get("lexical_rank", 0)),
            thermal_rank=int(data.get("thermal_rank", 0)),
            calibration_score=float(data["calibration_score"]),
            prime_confidence=float(data.get("prime_confidence", 0.0)),
            calibrated_probs=tuple(float(p) for p in data.get("calibrated_probs", ())),
            free_energy=float(data.get("free_energy", 0.0)),
            mahalanobis_dist=float(data.get("mahalanobis_dist", 0.0)),
            ood_rejected=bool(data.get("ood_rejected", False)),
            decision_code=str(data.get("decision_code", "")),
        )


@dataclass(frozen=True)
class CandidateCredential:
    """Immutable candidate credential bound to one query order and one schedule version."""

    credential_id: str
    kiln_id: str
    query_order_id: str
    epoch_id: str
    epoch_version: int
    config_hash: str
    snapshot_digest: str
    query_digest: str
    query: Dict[str, Any]
    seek_status: str
    candidates: Tuple[CredentialCandidate, ...]
    candidate_digest: str
    issued_at_utc: str
    issuance_guard: Dict[str, Any] = field(default_factory=dict)

    @property
    def version_tuple(self) -> Tuple[str, int, str]:
        return (self.epoch_id, int(self.epoch_version), self.config_hash)

    def candidate_ids(self) -> Tuple[str, ...]:
        return tuple(c.slot_id for c in self.candidates)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "credential_id": self.credential_id,
            "voucher_id": self.credential_id,
            "kiln_id": self.kiln_id,
            "query_order_id": self.query_order_id,
            "epoch_id": self.epoch_id,
            "epoch_version": self.epoch_version,
            "config_hash": self.config_hash,
            "snapshot_digest": self.snapshot_digest,
            "query_digest": self.query_digest,
            "query": self.query,
            "seek_status": self.seek_status,
            "candidate_count": len(self.candidates),
            "candidate_digest": self.candidate_digest,
            "issued_at_utc": self.issued_at_utc,
            "issuance_guard": self.issuance_guard,
            "candidates": [c.to_dict() for c in self.candidates],
        }

    def to_voucher_summary(self) -> Dict[str, Any]:
        """Self-contained ledger summary embedded in an ``anneal_vouchers`` row."""
        return {
            "kind": "candidate_credential",
            "credential_id": self.credential_id,
            "query_order_id": self.query_order_id,
            "epoch_id": self.epoch_id,
            "epoch_version": self.epoch_version,
            "config_hash": self.config_hash,
            "candidate_digest": self.candidate_digest,
            "candidate_count": len(self.candidates),
            "candidate_ids": list(self.candidate_ids()),
            "issuance_guard": self.issuance_guard,
            "credential": self.to_dict(),
        }

    @classmethod
    def from_row(cls, row: Dict[str, Any]) -> "CandidateCredential":
        import json

        query = json.loads(row["query_json"])
        candidates = tuple(
            CredentialCandidate.from_dict(item)
            for item in json.loads(row["candidates_json"])
        )
        return cls(
            credential_id=str(row["credential_id"]),
            kiln_id=str(row["kiln_id"]),
            query_order_id=str(row["query_order_id"]),
            epoch_id=str(row["epoch_id"]),
            epoch_version=int(row["epoch_version"]),
            config_hash=str(row["config_hash"]),
            snapshot_digest=str(row["snapshot_digest"]),
            query_digest=str(row["query_digest"]),
            query=query,
            seek_status=str(row["seek_status"]),
            candidates=candidates,
            candidate_digest=str(row["candidate_digest"]),
            issued_at_utc=str(row["issued_at_utc"]),
            issuance_guard=json.loads(row.get("issuance_guard_json") or "{}"),
        )


@dataclass(frozen=True)
class CredentialAdjudication:
    """System ruling on the reusable scope of a credential plus its audit basis."""

    adjudication_id: str
    credential_id: str
    kiln_id: str
    query_order_id: str
    verdict: str
    reuse_scope: str
    rule_codes: Tuple[str, ...]
    basis: Dict[str, Any]
    current_epoch_id: str
    current_epoch_version: int
    current_config_hash: str
    created_at_utc: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "adjudication_id": self.adjudication_id,
            "voucher_id": self.adjudication_id,
            "credential_id": self.credential_id,
            "kiln_id": self.kiln_id,
            "query_order_id": self.query_order_id,
            "verdict": self.verdict,
            "reuse_scope": self.reuse_scope,
            "rule_codes": list(self.rule_codes),
            "basis": self.basis,
            "current_pointer": {
                "epoch_id": self.current_epoch_id,
                "epoch_version": self.current_epoch_version,
                "config_hash": self.current_config_hash,
            },
            "created_at_utc": self.created_at_utc,
        }

    def to_voucher_summary(self) -> Dict[str, Any]:
        return {
            "kind": "credential_adjudication",
            "adjudication_id": self.adjudication_id,
            "credential_id": self.credential_id,
            "query_order_id": self.query_order_id,
            "verdict": self.verdict,
            "reuse_scope": self.reuse_scope,
            "rule_codes": list(self.rule_codes),
            "basis": self.basis,
        }

    @classmethod
    def from_row(cls, row: Dict[str, Any]) -> "CredentialAdjudication":
        import json

        return cls(
            adjudication_id=str(row["adjudication_id"]),
            credential_id=str(row["credential_id"]),
            kiln_id=str(row["kiln_id"]),
            query_order_id=str(row["query_order_id"]),
            verdict=str(row["verdict"]),
            reuse_scope=str(row["reuse_scope"]),
            rule_codes=tuple(json.loads(row["rule_codes_json"])),
            basis=json.loads(row["basis_json"]),
            current_epoch_id=str(row["current_epoch_id"]),
            current_epoch_version=int(row["current_epoch_version"]),
            current_config_hash=str(row["current_config_hash"]),
            created_at_utc=str(row["created_at_utc"]),
        )


@dataclass(frozen=True)
class SearchPipelineResult:
    """One end-to-end search execution whose pieces all belong to the same schedule version."""

    epoch_id: str
    epoch_version: int
    config_hash: str
    snapshot_digest: str
    fence: Any
    seek_response: Any
    rank_report: Any
    slot_seq_by_id: Dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class CredentialIssueOutcome:
    """Result of an idempotent credential issue/replay call."""

    credential: CandidateCredential
    execution: Optional[SearchPipelineResult]
    replayed: bool
