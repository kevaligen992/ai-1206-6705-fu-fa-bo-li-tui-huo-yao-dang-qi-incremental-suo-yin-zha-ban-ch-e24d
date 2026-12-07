"""Public service facade for multi-path kiln slot lookup and config-hash caching."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Sequence

from anneal_kiln_index.core import EpochCacheRegistry, compute_config_hash
from anneal_kiln_index.lehr_zone_seg.contracts import ZoneSegmentSnapshot
from anneal_kiln_index.lehr_zone_seg.service import LehrZoneSegmentService
from anneal_kiln_index.shatter_tombstone.contracts import RevocationFence

from .contracts import KilnSeekQuery, PoolEvalMetrics, SeekResponse, SeekStatus
from .rrf_seeker import evaluate_pool_metrics, fuse_candidates_rrf_ips


class KilnSlotSeekService:
    """Multi-path candidate retriever with RRF fusion, IPS debiasing, and cache invalidation."""

    CACHE_NAMESPACE = "kiln_slot_seek"

    def __init__(
        self,
        segment_service: LehrZoneSegmentService,
        cache_registry: Optional[EpochCacheRegistry] = None,
        policy: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._segment_service = segment_service
        self._cache = cache_registry or EpochCacheRegistry()
        pol = policy or {}
        self._rrf_k = int(pol.get("rrf_k", 60))
        self._lexical_weight = float(pol.get("lexical_weight", 0.55))
        self._thermal_weight = float(pol.get("thermal_vector_weight", 0.45))
        self._ips_clip_min = float(pol.get("ips_propensity_clip_min", 0.12))
        self._ips_decay = float(pol.get("ips_position_decay", 0.82))
        self._local_memo: Dict[str, SeekResponse] = {}
        self._cache.register_hook(self.CACHE_NAMESPACE, self._on_epoch_invalidated)

    def _on_epoch_invalidated(self, new_epoch_id: str, new_config_hash: str) -> None:
        stale = [
            k
            for k, resp in self._local_memo.items()
            if resp.epoch_id != new_epoch_id or resp.config_hash != new_config_hash
        ]
        for k in stale:
            self._local_memo.pop(k, None)

    def invalidate_cache(self, new_epoch_id: str, new_config_hash: str) -> None:
        self._on_epoch_invalidated(new_epoch_id, new_config_hash)

    def seek(
        self,
        snapshot: ZoneSegmentSnapshot,
        query: KilnSeekQuery,
        fence: Optional[RevocationFence] = None,
        strict_band_only: bool = False,
    ) -> SeekResponse:
        query_digest = compute_config_hash(
            {
                "snapshot_digest": snapshot.snapshot_digest,
                "zone": query.zone.upper(),
                "thickness_mm": query.thickness_mm,
                "width_mm": query.width_mm,
                "ramp": query.ramp_c_per_min,
                "profile": list(query.desired_thermal_profile),
                "top_k": query.top_k,
                "lexical_scale": query.lexical_scale,
                "strict_band_only": strict_band_only,
                "revoked": sorted(fence.revoked_seq_by_slot.items()) if fence else [],
            }
        )
        cached = self._cache.get(
            namespace=self.CACHE_NAMESPACE,
            epoch_id=snapshot.epoch_id,
            config_hash=snapshot.config_hash,
            upstream_digest=query_digest,
        )
        if cached is not None:
            return SeekResponse(
                status=cached.status,
                epoch_id=cached.epoch_id,
                config_hash=cached.config_hash,
                cache_hit=True,
                candidates=cached.candidates,
                total_pool_size=cached.total_pool_size,
                tombstoned_pool_size=cached.tombstoned_pool_size,
                diagnostic_message=cached.diagnostic_message,
            )

        lookup = self._segment_service.lookup_candidates(
            snapshot=snapshot,
            zone=query.zone,
            thickness_mm=query.thickness_mm,
            width_mm=query.width_mm,
        )
        raw_postings = lookup.matched_postings
        if strict_band_only:
            raw_postings = tuple(
                p
                for p in raw_postings
                if p.thickness_band_id == lookup.thickness_band_id
                and p.width_band_id == lookup.width_band_id
            )

        if fence is not None:
            active_postings = tuple(
                p for p in raw_postings if not fence.is_revoked(p.slot_id, p.seq)
            )
            tombstoned_cnt = len(raw_postings) - len(active_postings)
        else:
            active_postings = raw_postings
            tombstoned_cnt = snapshot.purged_tombstone_count

        if not active_postings:
            zone_upper = query.zone.strip().upper()
            zone_tombstoned = zone_upper in snapshot.purged_zones
            status = (
                SeekStatus.ALL_CANDIDATES_TOMBSTONED
                if (tombstoned_cnt > 0 or (zone_tombstoned and not snapshot.zone_index.get(zone_upper)))
                else SeekStatus.EMPTY_CANDIDATE_POOL
            )
            resp = SeekResponse(
                status=status,
                epoch_id=snapshot.epoch_id,
                config_hash=snapshot.config_hash,
                cache_hit=False,
                candidates=(),
                total_pool_size=0,
                tombstoned_pool_size=tombstoned_cnt,
                diagnostic_message=f"No active kiln slots in zone={query.zone} ({status.value})",
            )
            self._cache.put(self.CACHE_NAMESPACE, snapshot.epoch_id, snapshot.config_hash, query_digest, resp)
            self._local_memo[query_digest] = resp
            return resp

        candidates = tuple(
            fuse_candidates_rrf_ips(
                postings=active_postings,
                query=query,
                thk_band=lookup.thickness_band_id,
                wid_band=lookup.width_band_id,
                rrf_k=self._rrf_k,
                lexical_weight=self._lexical_weight,
                thermal_weight=self._thermal_weight,
                ips_decay=self._ips_decay,
                ips_clip_min=self._ips_clip_min,
            )
        )
        resp = SeekResponse(
            status=SeekStatus.OK,
            epoch_id=snapshot.epoch_id,
            config_hash=snapshot.config_hash,
            cache_hit=False,
            candidates=candidates,
            total_pool_size=len(active_postings),
            tombstoned_pool_size=tombstoned_cnt,
            diagnostic_message="Ranked active candidates via RRF+IPS",
        )
        self._cache.put(self.CACHE_NAMESPACE, snapshot.epoch_id, snapshot.config_hash, query_digest, resp)
        self._local_memo[query_digest] = resp
        return resp

    def evaluate_metrics(
        self,
        retrieved_ids: Sequence[str],
        relevant_ids: Iterable[str],
        k: int = 5,
        tombstoned_pool_size: int = 0,
    ) -> PoolEvalMetrics:
        return evaluate_pool_metrics(
            retrieved_ids=retrieved_ids,
            relevant_ids=relevant_ids,
            k=k,
            tombstoned_pool_size=tombstoned_pool_size,
        )
