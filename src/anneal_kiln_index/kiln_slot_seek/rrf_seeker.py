"""Reciprocal Rank Fusion (RRF), IPS exposure debiasing, and empty-pool-safe IR metrics."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Set, Tuple

from anneal_kiln_index.lehr_zone_seg.contracts import PostingEntry

from .contracts import KilnSeekQuery, PoolEvalMetrics, SeekCandidate, SeekStatus


def safe_cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity across shared prefix length with zero-norm protection."""
    n = min(len(vec_a), len(vec_b))
    if n == 0:
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for i in range(n):
        a = float(vec_a[i])
        b = float(vec_b[i])
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    denom = math.sqrt(norm_a) * math.sqrt(norm_b)
    if denom <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / denom))


def compute_lexical_match_score(
    posting: PostingEntry,
    query: KilnSeekQuery,
    thk_band: str,
    wid_band: str,
) -> float:
    """Score structural compatibility (range 0..40 * lexical_scale) for zone, thickness, width, and ramp."""
    score = 0.0
    if posting.zone == query.zone.strip().upper():
        score += 14.0
    if posting.thickness_band_id == thk_band:
        score += 10.0
    if posting.width_band_id == wid_band:
        score += 6.0
    thk_diff = abs(posting.thickness_mm - query.thickness_mm)
    score += max(0.0, 5.0 - thk_diff * 0.8)
    ramp_diff = abs(posting.ramp_c_per_min - query.ramp_c_per_min)
    score += max(0.0, 5.0 - ramp_diff * 1.2)
    return score * query.lexical_scale


def compute_ips_weight(
    exposure_rank: int,
    position_decay: float = 0.82,
    clip_min: float = 0.12,
) -> float:
    """Compute clipped Inverse Propensity Scoring weight to debias lower-ranked tail slots."""
    rank_idx = max(1, int(exposure_rank)) - 1
    propensity = max(clip_min, position_decay ** rank_idx)
    return 1.0 / propensity


def fuse_candidates_rrf_ips(
    postings: Sequence[PostingEntry],
    query: KilnSeekQuery,
    thk_band: str,
    wid_band: str,
    rrf_k: int = 60,
    lexical_weight: float = 0.55,
    thermal_weight: float = 0.45,
    ips_decay: float = 0.82,
    ips_clip_min: float = 0.12,
) -> List[SeekCandidate]:
    """Rank postings on two heterogeneous channels with IPS debiasing and fuse via RRF."""
    if not postings:
        return []

    scored_raw: List[Tuple[PostingEntry, float, float, float]] = []
    for entry in postings:
        lex = compute_lexical_match_score(entry, query, thk_band, wid_band)
        cos = safe_cosine_similarity(entry.thermal_profile, query.desired_thermal_profile)
        ips_w = compute_ips_weight(entry.exposure_rank, position_decay=ips_decay, clip_min=ips_clip_min)
        scored_raw.append((entry, lex, cos, ips_w))

    # Path 1 rank: IPS-weighted lexical compatibility (invariant to constant scaling of lex!)
    lex_sorted = sorted(
        scored_raw,
        key=lambda item: (-(item[1] * item[3]), item[0].slot_id),
    )
    lex_ranks: Dict[str, int] = {item[0].slot_id: idx for idx, item in enumerate(lex_sorted, start=1)}

    # Path 2 rank: IPS-weighted positive thermal cosine similarity
    vec_sorted = sorted(
        scored_raw,
        key=lambda item: (-((item[2] + 1.0) * 0.5 * item[3]), item[0].slot_id),
    )
    vec_ranks: Dict[str, int] = {item[0].slot_id: idx for idx, item in enumerate(vec_sorted, start=1)}

    fused: List[SeekCandidate] = []
    for entry, lex, cos, ips_w in scored_raw:
        r_lex = lex_ranks[entry.slot_id]
        r_vec = vec_ranks[entry.slot_id]
        rrf = (lexical_weight / float(rrf_k + r_lex)) + (thermal_weight / float(rrf_k + r_vec))
        fused.append(
            SeekCandidate(
                slot_id=entry.slot_id,
                zone=entry.zone,
                thickness_mm=entry.thickness_mm,
                width_mm=entry.width_mm,
                ramp_c_per_min=entry.ramp_c_per_min,
                exposure_rank=entry.exposure_rank,
                lexical_score=lex,
                cosine_score=cos,
                ips_weight=ips_w,
                lexical_rank=r_lex,
                thermal_rank=r_vec,
                rrf_score=rrf,
                sensor_series=entry.sensor_series,
                residual_stress_mpa=entry.residual_stress_mpa,
                edge_bow_mm=entry.edge_bow_mm,
            )
        )

    fused.sort(key=lambda c: (-c.rrf_score, c.slot_id))
    return fused[: max(1, query.top_k)]


def evaluate_pool_metrics(
    retrieved_ids: Sequence[str],
    relevant_ids: Iterable[str],
    k: int = 5,
    tombstoned_pool_size: int = 0,
) -> PoolEvalMetrics:
    """Evaluate Precision@K, Recall@K, and NDCG@K safely without 0/0 division on empty pools."""
    rel_set: Set[str] = set(relevant_ids)
    top = list(retrieved_ids[: max(1, k)])
    if not top:
        status = (
            SeekStatus.ALL_CANDIDATES_TOMBSTONED
            if tombstoned_pool_size > 0
            else SeekStatus.EMPTY_CANDIDATE_POOL
        )
        return PoolEvalMetrics(
            precision_at_k=0.0,
            recall_at_k=0.0,
            ndcg_at_k=0.0,
            empty_pool_count=1,
            status=status,
        )
    if not rel_set:
        return PoolEvalMetrics(
            precision_at_k=0.0,
            recall_at_k=0.0,
            ndcg_at_k=0.0,
            empty_pool_count=1,
            status=SeekStatus.EMPTY_CANDIDATE_POOL,
        )

    hits = sum(1 for sid in top if sid in rel_set)
    precision = hits / float(len(top))
    recall = hits / float(len(rel_set))

    dcg = 0.0
    for rank_idx, sid in enumerate(top, start=1):
        if sid in rel_set:
            dcg += 1.0 / math.log2(rank_idx + 1.0)
    ideal_hits = min(len(rel_set), len(top))
    idcg = sum(1.0 / math.log2(idx + 1.0) for idx in range(1, ideal_hits + 1))
    ndcg = (dcg / idcg) if idcg > 0.0 else 0.0

    return PoolEvalMetrics(
        precision_at_k=precision,
        recall_at_k=recall,
        ndcg_at_k=ndcg,
        empty_pool_count=0,
        status=SeekStatus.OK,
    )
