"""Candidate credential subsystem: version-pinned search receipts and system adjudication.

The credential gives shift scheduling a stable, ledger-queryable reference to one search
result without re-querying on every abort; the adjudicator rules how far the frozen result
may still be reused after revocations or epoch switch/rollback collisions.
"""

from .builder import build_adjudication, build_candidate_credential, reconstruct_query
from .contracts import (
    RULE_ALL_CANDIDATES_REVOKED,
    RULE_CALIBRATION_SCORE_DRIFT,
    RULE_CALIBRATION_SCORE_STABLE,
    RULE_CANDIDATE_REVOKED_AFTER_ISSUE,
    RULE_FENCE_REVALIDATED_AT_COMMIT,
    RULE_NO_CANDIDATES_AT_ISSUANCE,
    RULE_RECOMPUTED_ON_CURRENT_STATE,
    RULE_VERSION_PIN_MATCH,
    RULE_VERSION_SUPERSEDED,
    SCORE_DRIFT_EPS,
    CandidateCredential,
    CredentialAdjudication,
    CredentialCandidate,
    CredentialIssueOutcome,
    CredentialVerdict,
    ReuseScope,
    SearchPipelineResult,
)
from .service import CandidateCredentialService

# Compatibility aliases for callers that refer to the feature as a "candidate voucher".
CandidateVoucher = CandidateCredential
CredentialVoucher = CandidateCredential
CandidateVoucherService = CandidateCredentialService

__all__ = [
    "CandidateCredential",
    "CandidateCredentialService",
    "CandidateVoucher",
    "CandidateVoucherService",
    "CredentialAdjudication",
    "CredentialCandidate",
    "CredentialIssueOutcome",
    "CredentialVerdict",
    "CredentialVoucher",
    "ReuseScope",
    "SearchPipelineResult",
    "build_adjudication",
    "build_candidate_credential",
    "reconstruct_query",
    "SCORE_DRIFT_EPS",
    "RULE_ALL_CANDIDATES_REVOKED",
    "RULE_CALIBRATION_SCORE_DRIFT",
    "RULE_CALIBRATION_SCORE_STABLE",
    "RULE_CANDIDATE_REVOKED_AFTER_ISSUE",
    "RULE_FENCE_REVALIDATED_AT_COMMIT",
    "RULE_NO_CANDIDATES_AT_ISSUANCE",
    "RULE_RECOMPUTED_ON_CURRENT_STATE",
    "RULE_VERSION_PIN_MATCH",
    "RULE_VERSION_SUPERSEDED",
]
