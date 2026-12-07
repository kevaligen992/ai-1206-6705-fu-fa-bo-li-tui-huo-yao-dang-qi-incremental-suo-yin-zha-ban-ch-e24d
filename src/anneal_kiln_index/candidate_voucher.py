"""Compatibility alias module for the candidate credential (候选凭证) subsystem.

The feature is implemented in :mod:`anneal_kiln_index.candidate_credential`; this module
re-exports the same public surface under the ``candidate_voucher`` naming used by the
journal voucher vocabulary.
"""

from .candidate_credential import (
    CandidateCredential,
    CandidateCredentialService,
    CredentialAdjudication,
    CredentialCandidate,
    CredentialVerdict,
    ReuseScope,
    build_adjudication,
    build_candidate_credential,
)
from .candidate_credential.contracts import CredentialIssueOutcome, SearchPipelineResult

# Domain aliases.
CandidateVoucher = CandidateCredential
CandidateVoucherService = CandidateCredentialService
CandidateVoucherCandidate = CredentialCandidate
VoucherAdjudication = CredentialAdjudication

__all__ = [
    "CandidateCredential",
    "CandidateCredentialService",
    "CandidateVoucher",
    "CandidateVoucherCandidate",
    "CandidateVoucherService",
    "CredentialAdjudication",
    "CredentialCandidate",
    "CredentialIssueOutcome",
    "CredentialVerdict",
    "ReuseScope",
    "SearchPipelineResult",
    "VoucherAdjudication",
    "build_adjudication",
    "build_candidate_credential",
]
