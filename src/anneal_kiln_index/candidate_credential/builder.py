"""Pure credential construction and system adjudication rules.

The adjudicator compares a frozen credential against the *current* committed schedule pointer,
tombstone fence, and a fresh replay of the identical query. It never mutates the credential:
the frozen candidate/score snapshot remains the issuance evidence, while the ruling states
exactly which slice of the original result may still be used and which scores must be replaced
by recomputed values.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from anneal_kiln_index.core import compute_config_hash
from anneal_kiln_index.kiln_slot_seek.contracts import KilnSeekQuery

from .contracts import (
    RULE_ALL_CANDIDATES_REVOKED,
    RULE_CALIBRATION_SCORE_DRIFT,
    RULE_CALIBRATION_SCORE_STABLE,
    RULE_CANDIDATE_REVOKED_AFTER_ISSUE,
    RULE_NO_CANDIDATES_AT_ISSUANCE,
    RULE_RECOMPUTED_ON_CURRENT_STATE,
    RULE_VERSION_PIN_MATCH,
    RULE_VERSION_SUPERSEDED,
    SCORE_DRIFT_EPS,
    CandidateCredential,
    CredentialAdjudication,
    CredentialCandidate,
    CredentialVerdict,
    ReuseScope,
    SearchPipelineResult,
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_query_dict(query: KilnSeekQuery, strict_band_only: bool) -> Dict[str, Any]:
    """Canonical JSON-safe query identity shared by issuance and replay."""
    return {
        "kiln_id": str(query.kiln_id),
        "zone": str(query.zone).strip().upper(),
        "thickness_mm": float(query.thickness_mm),
        "width_mm": int(query.width_mm),
        "ramp_c_per_min": float(query.ramp_c_per_min),
        "desired_thermal_profile": [float(v) for v in query.desired_thermal_profile],
        "top_k": int(query.top_k),
        "lexical_scale": float(query.lexical_scale),
        "strict_band_only": bool(strict_band_only),
    }


def reconstruct_query(query_dict: Dict[str, Any]) -> Tuple[KilnSeekQuery, bool]:
    """Rebuild a :class:`KilnSeekQuery` from a persisted canonical query dict."""
    strict = bool(query_dict.get("strict_band_only", False))
    kwargs: Dict[str, Any] = {
        key: value
        for key, value in query_dict.items()
        if key != "strict_band_only"
    }
    if "desired_thermal_profile" in kwargs:
        kwargs["desired_thermal_profile"] = tuple(float(v) for v in kwargs["desired_thermal_profile"])
    if "zone" in kwargs:
        kwargs["zone"] = str(kwargs["zone"]).upper()
    return KilnSeekQuery(**kwargs), strict


def _candidate_digest(candidates: Sequence[CredentialCandidate]) -> str:
    return compute_config_hash(
        {
            "candidates": [
                {
                    "slot_id": c.slot_id,
                    "slot_seq": c.slot_seq,
                    "rrf_score": c.rrf_score,
                    "calibration_score": c.calibration_score,
                    "prime_confidence": c.prime_confidence,
                    "calibrated_probs": list(c.calibrated_probs),
                    "calibrated_rank": c.calibrated_rank,
                    "seek_rank": c.seek_rank,
                }
                for c in sorted(candidates, key=lambda c: c.slot_id)
            ]
        }
    )


def build_candidate_credential(
    *,
    kiln_id: str,
    query_order_id: str,
    query: KilnSeekQuery,
    strict_band_only: bool,
    pipeline: SearchPipelineResult,
    issuance_guard: Optional[Dict[str, Any]] = None,
    issued_at_utc: Optional[str] = None,
) -> CandidateCredential:
    """Freeze candidates + calibration scores from one pipeline execution/version."""
    query_dict = canonical_query_dict(query, strict_band_only)
    query_digest = compute_config_hash(query_dict)

    rank_by_id: Dict[str, Any] = {r.slot_id: r for r in pipeline.rank_report.ranked_candidates}
    calibrated_rank_by_id = {
        r.slot_id: index + 1 for index, r in enumerate(pipeline.rank_report.ranked_candidates)
    }
    seek_rank_by_id = {
        c.slot_id: index + 1 for index, c in enumerate(pipeline.seek_response.candidates)
    }

    candidates: List[CredentialCandidate] = []
    for seek_candidate in pipeline.seek_response.candidates:
        ranked = rank_by_id.get(seek_candidate.slot_id)
        candidates.append(
            CredentialCandidate(
                slot_id=seek_candidate.slot_id,
                slot_seq=int(pipeline.slot_seq_by_id.get(seek_candidate.slot_id, 0)),
                zone=seek_candidate.zone,
                calibrated_rank=int(calibrated_rank_by_id.get(seek_candidate.slot_id, 0)),
                seek_rank=int(seek_rank_by_id[seek_candidate.slot_id]),
                rrf_score=float(seek_candidate.rrf_score),
                lexical_rank=int(seek_candidate.lexical_rank),
                thermal_rank=int(seek_candidate.thermal_rank),
                calibration_score=float(ranked.final_rank_score) if ranked is not None else 0.0,
                prime_confidence=float(ranked.prime_confidence) if ranked is not None else 0.0,
                calibrated_probs=tuple(float(p) for p in ranked.calibrated_probs)
                if ranked is not None
                else (),
                free_energy=float(ranked.free_energy) if ranked is not None else 0.0,
                mahalanobis_dist=float(ranked.mahalanobis_dist) if ranked is not None else 0.0,
                ood_rejected=bool(ranked.ood_rejected) if ranked is not None else False,
                decision_code=ranked.decision_code if ranked is not None else "NOT_CALIBRATED",
            )
        )
    # Present the credential in frozen calibrated scheduling order.
    candidates.sort(key=lambda c: (c.calibrated_rank if c.calibrated_rank > 0 else 10_000, c.slot_id))

    candidate_digest = _candidate_digest(candidates)
    issued = issued_at_utc or utc_now_iso()
    credential_id = (
        "CCR-"
        + compute_config_hash(
            {
                "kiln_id": kiln_id,
                "query_order_id": query_order_id,
                "query_digest": query_digest,
                "epoch_id": pipeline.epoch_id,
                "epoch_version": pipeline.epoch_version,
                "config_hash": pipeline.config_hash,
                "candidate_digest": candidate_digest,
            }
        )[:16]
    )
    guard = dict(issuance_guard or {})
    guard.update(
        {
            "seek_status": pipeline.seek_response.status.value,
            "total_pool_size": int(pipeline.seek_response.total_pool_size),
            "tombstoned_pool_size": int(pipeline.seek_response.tombstoned_pool_size),
            "candidate_count": len(candidates),
        }
    )
    return CandidateCredential(
        credential_id=credential_id,
        kiln_id=kiln_id,
        query_order_id=str(query_order_id),
        epoch_id=pipeline.epoch_id,
        epoch_version=int(pipeline.epoch_version),
        config_hash=pipeline.config_hash,
        snapshot_digest=pipeline.snapshot_digest,
        query_digest=query_digest,
        query=query_dict,
        seek_status=pipeline.seek_response.status.value,
        candidates=tuple(candidates),
        candidate_digest=candidate_digest,
        issued_at_utc=issued,
        issuance_guard=guard,
    )


def _rule(code: str, message: str) -> Dict[str, str]:
    return {"code": code, "message": message}


def build_adjudication(
    credential: CandidateCredential,
    *,
    current_pointer: Any,
    pipeline: Optional[SearchPipelineResult] = None,
    adjudicated_at_utc: Optional[str] = None,
) -> CredentialAdjudication:
    """Adjudicate the reusable scope of ``credential`` against current committed state."""
    created_at = adjudicated_at_utc or utc_now_iso()
    pinned = {
        "epoch_id": credential.epoch_id,
        "epoch_version": credential.epoch_version,
        "config_hash": credential.config_hash,
    }
    current = {
        "epoch_id": str(current_pointer.active_epoch_id),
        "epoch_version": int(current_pointer.epoch_version),
        "config_hash": str(current_pointer.config_hash),
    }
    version_match = pinned == current

    rules: List[Dict[str, str]] = []
    rule_codes: List[str] = []

    def add_rule(code: str, message: str) -> None:
        rule_codes.append(code)
        rules.append(_rule(code, message))

    add_rule(
        RULE_VERSION_PIN_MATCH if version_match else RULE_VERSION_SUPERSEDED,
        "Credential pin matches the active schedule pointer"
        if version_match
        else "Active schedule pointer changed after credential issuance; the credential is "
        "bound to a superseded schedule version",
    )
    if pipeline is not None:
        add_rule(
            RULE_RECOMPUTED_ON_CURRENT_STATE,
            "Identical query replayed against the current snapshot, fence, and calibration policy",
        )

    fence = pipeline.fence if pipeline is not None else None

    # --- Revocation strikes for frozen candidates -------------------------------------
    revoked_details: List[Dict[str, Any]] = []
    struck_ids: List[str] = []
    for cand in credential.candidates:
        tomb_seq = None
        reason = ""
        is_revoked = False
        if fence is not None:
            tomb_seq = fence.revoked_seq_by_slot.get(cand.slot_id)
            reason = fence.reasons_by_slot.get(cand.slot_id, "")
            is_revoked = fence.is_revoked(cand.slot_id, cand.slot_seq)
        if is_revoked:
            struck_ids.append(cand.slot_id)
            revoked_details.append(
                {
                    "slot_id": cand.slot_id,
                    "slot_seq": cand.slot_seq,
                    "tombstone_seq": tomb_seq,
                    "reason_code": reason or "UNKNOWN",
                }
            )
    if revoked_details:
        add_rule(
            RULE_CANDIDATE_REVOKED_AFTER_ISSUE,
            f"{len(revoked_details)} credential candidate(s) are now covered by an effective "
            "shatter/roller-jam tombstone and must be struck from any scheduling reference",
        )

    # --- Score reconciliation against a fresh identical-query replay --------------------
    fresh_cal_by_id: Dict[str, Any] = {}
    fresh_seek_by_id: Dict[str, Any] = {}
    current_seek_status = None
    if pipeline is not None:
        current_seek_status = pipeline.seek_response.status.value
        fresh_cal_by_id = {r.slot_id: r for r in pipeline.rank_report.ranked_candidates}
        fresh_seek_by_id = {c.slot_id: c for c in pipeline.seek_response.candidates}

    reconciliation: List[Dict[str, Any]] = []
    drifted_ids: List[str] = []
    for cand in credential.candidates:
        fresh_rank = fresh_cal_by_id.get(cand.slot_id)
        fresh_seek = fresh_seek_by_id.get(cand.slot_id)
        current_cal = float(fresh_rank.final_rank_score) if fresh_rank is not None else None
        current_rrf = float(fresh_seek.rrf_score) if fresh_seek is not None else None
        cal_delta = (
            round(cand.calibration_score - current_cal, 12) if current_cal is not None else None
        )
        rrf_delta = (
            round(cand.rrf_score - current_rrf, 12) if current_rrf is not None else None
        )
        drifted = (
            version_match
            and current_cal is not None
            and abs(cand.calibration_score - current_cal) > SCORE_DRIFT_EPS
        )
        if drifted:
            drifted_ids.append(cand.slot_id)
        reconciliation.append(
            {
                "slot_id": cand.slot_id,
                "frozen_calibrated_rank": cand.calibrated_rank,
                "frozen_rrf_score": cand.rrf_score,
                "current_rrf_score": current_rrf,
                "rrf_delta": rrf_delta,
                "frozen_calibration_score": cand.calibration_score,
                "current_calibration_score": current_cal,
                "calibration_score_delta": cal_delta,
                "score_drifted": drifted,
                "recomputed": current_cal is not None,
                "cross_version_comparison": not version_match,
            }
        )

    surviving = [c for c in credential.candidates if c.slot_id not in set(struck_ids)]
    survivor_ids = {c.slot_id for c in surviving}
    survivor_drifted_ids = [sid for sid in drifted_ids if sid in survivor_ids]
    if version_match and surviving:
        if survivor_drifted_ids:
            add_rule(
                RULE_CALIBRATION_SCORE_DRIFT,
                "Pool rank composition changed after a same-zone revocation; frozen calibration "
                f"scores of {len(survivor_drifted_ids)} surviving candidate(s) no longer match "
                "a recomputation",
            )
        else:
            add_rule(
                RULE_CALIBRATION_SCORE_STABLE,
                "Frozen RRF and calibration scores of surviving candidates match the "
                "recomputation within tolerance",
            )

    # --- Verdict and reuse scope synthesis ----------------------------------------------
    usable_candidates: List[Dict[str, Any]] = []
    if not credential.candidates:
        verdict = CredentialVerdict.NOT_REUSABLE.value
        scope = ReuseScope.NONE.value
        add_rule(
            RULE_NO_CANDIDATES_AT_ISSUANCE,
            f"Credential was issued with seek status {credential.seek_status} and no candidates",
        )
    elif not version_match:
        verdict = CredentialVerdict.VERSION_SUPERSEDED.value
        scope = ReuseScope.AUDIT_PINNED_VERSION_ONLY.value
    elif len(struck_ids) == len(credential.candidates):
        verdict = CredentialVerdict.NOT_REUSABLE.value
        scope = ReuseScope.NONE.value
        add_rule(
            RULE_ALL_CANDIDATES_REVOKED,
            "Every credential candidate has since been revoked by an effective tombstone; "
            "the original result has no referenceable candidate",
        )
    elif struck_ids:
        verdict = CredentialVerdict.PARTIALLY_REUSABLE.value
        scope = ReuseScope.CURRENT_SHIFT_SURVIVORS_ONLY.value
        for cand in surviving:
            entry = next(r for r in reconciliation if r["slot_id"] == cand.slot_id)
            recomputed_score = entry["current_calibration_score"]
            drifted = bool(entry["score_drifted"])
            usable_candidates.append(
                {
                    "slot_id": cand.slot_id,
                    "frozen_calibrated_rank": cand.calibrated_rank,
                    "frozen_calibration_score": cand.calibration_score,
                    "effective_calibration_score": recomputed_score
                    if drifted and recomputed_score is not None
                    else cand.calibration_score,
                    "score_source": "RECOMPUTED_CURRENT_POOL" if drifted else "FROZEN",
                    "score_drifted": drifted,
                    "decision_code": cand.decision_code,
                    "ood_rejected": cand.ood_rejected,
                }
            )
    elif drifted_ids:
        verdict = CredentialVerdict.REUSABLE_RECALIBRATED.value
        scope = ReuseScope.CURRENT_SHIFT_WITH_RECOMPUTED_SCORES.value
        for cand in credential.candidates:
            entry = next(r for r in reconciliation if r["slot_id"] == cand.slot_id)
            recomputed_score = entry["current_calibration_score"]
            usable_candidates.append(
                {
                    "slot_id": cand.slot_id,
                    "frozen_calibrated_rank": cand.calibrated_rank,
                    "frozen_calibration_score": cand.calibration_score,
                    "effective_calibration_score": recomputed_score
                    if recomputed_score is not None
                    else cand.calibration_score,
                    "score_source": "RECOMPUTED_CURRENT_POOL"
                    if entry["score_drifted"]
                    else "FROZEN",
                    "score_drifted": bool(entry["score_drifted"]),
                    "decision_code": cand.decision_code,
                    "ood_rejected": cand.ood_rejected,
                }
            )
    else:
        verdict = CredentialVerdict.REUSABLE_AS_IS.value
        scope = ReuseScope.CURRENT_SHIFT_DIRECT.value
        for cand in credential.candidates:
            usable_candidates.append(
                {
                    "slot_id": cand.slot_id,
                    "frozen_calibrated_rank": cand.calibrated_rank,
                    "frozen_calibration_score": cand.calibration_score,
                    "effective_calibration_score": cand.calibration_score,
                    "score_source": "FROZEN",
                    "score_drifted": False,
                    "decision_code": cand.decision_code,
                    "ood_rejected": cand.ood_rejected,
                }
            )

    adjudication_id = "ADJ-" + compute_config_hash(
        {
            "credential_id": credential.credential_id,
            "verdict": verdict,
            "created_at": created_at,
            "rule_codes": rule_codes,
        }
    )[:16]
    basis: Dict[str, Any] = {
        "engine": "candidate_credential.adjudicate_v1",
        "adjudicated_at_utc": created_at,
        "summary": _adjudication_summary(verdict, len(credential.candidates), struck_ids, drifted_ids),
        "version_check": {
            "pinned": pinned,
            "current": current,
            "match": version_match,
        },
        "current_seek_status": current_seek_status,
        "revoked_candidates": revoked_details,
        "struck_candidate_ids": struck_ids,
        "drifted_candidate_ids": drifted_ids,
        "score_reconciliation": reconciliation,
        "usable_candidates": usable_candidates,
        "rule_evidence": rules,
        "reuse_guidance": _reuse_guidance(verdict),
    }
    return CredentialAdjudication(
        adjudication_id=adjudication_id,
        credential_id=credential.credential_id,
        kiln_id=credential.kiln_id,
        query_order_id=credential.query_order_id,
        verdict=verdict,
        reuse_scope=scope,
        rule_codes=tuple(rule_codes),
        basis=basis,
        current_epoch_id=current["epoch_id"],
        current_epoch_version=current["epoch_version"],
        current_config_hash=current["config_hash"],
        created_at_utc=created_at,
    )


def _adjudication_summary(verdict: str, total: int, struck: Sequence[str], drifted: Sequence[str]) -> str:
    if verdict == CredentialVerdict.REUSABLE_AS_IS.value:
        return (
            f"All {total} frozen candidate(s) remain effective on the pinned schedule version "
            "with stable calibration scores; the credential may be cited directly for the "
            "current shift."
        )
    if verdict == CredentialVerdict.REUSABLE_RECALIBRATED.value:
        return (
            f"All {total} candidate(s) remain effective, but calibration scores drifted for "
            f"{len(drifted)} slot(s) after a same-zone revocation changed RRF ranks; reuse the "
            "frozen shortlist with the recomputed scores."
        )
    if verdict == CredentialVerdict.PARTIALLY_REUSABLE.value:
        return (
            f"{len(struck)} of {total} credential candidate(s) were effectively revoked and are "
            "struck; only the surviving candidate(s) may be referenced, using adjudication "
            "recomputed scores where drift occurred."
        )
    if verdict == CredentialVerdict.NOT_REUSABLE.value:
        return "No credential candidate remains referenceable under the current committed state."
    return (
        "The active schedule version changed after issuance (switch/rollback/policy refresh); "
        "the credential is valid evidence only for its pinned version and cannot drive the "
        "current shift scheduling."
    )


def _reuse_guidance(verdict: str) -> str:
    return {
        CredentialVerdict.REUSABLE_AS_IS.value: "CITE_CREDENTIAL_FROZEN_CANDIDATES_AND_SCORES",
        CredentialVerdict.REUSABLE_RECALIBRATED.value: "CITE_CREDENTIAL_SHORTLIST_USE_ADJUDICATION_SCORES",
        CredentialVerdict.PARTIALLY_REUSABLE.value: "CITE_ONLY_USABLE_CANDIDATES_WITH_EFFECTIVE_SCORES",
        CredentialVerdict.NOT_REUSABLE.value: "DO_NOT_CITE_ISSUE_NEW_CREDENTIAL_AFTER_REQUERY",
        CredentialVerdict.VERSION_SUPERSEDED.value: "AUDIT_ONLY_ISSUE_NEW_CREDENTIAL_ON_CURRENT_VERSION",
    }.get(verdict, "MANUAL_REVIEW")
