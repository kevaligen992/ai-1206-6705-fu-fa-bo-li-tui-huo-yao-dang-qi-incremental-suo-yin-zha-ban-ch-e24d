"""Public service facade for inverted lehr zone segment construction and config-hash-cached lookup."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from anneal_kiln_index.core import EpochCacheRegistry, compute_config_hash
from anneal_kiln_index.ribbon_delta_in.contracts import RibbonSlotEvent
from anneal_kiln_index.shatter_tombstone.contracts import RevocationFence

from .contracts import BandInterval, PostingEntry, SegmentLookupResult, ZoneSegmentSnapshot
from .inverted_segment import (
    DEFAULT_THICKNESS_BANDS,
    DEFAULT_WIDTH_BANDS,
    build_zone_segment,
    merge_segments_with_fence,
    parse_band_intervals,
    resolve_half_open_band,
)


class LehrZoneSegmentService:
    """Manages immutable inverted segments and config-hash-bound lookup caches."""

    CACHE_NAMESPACE = "lehr_zone_seg"

    def __init__(
        self,
        cache_registry: Optional[EpochCacheRegistry] = None,
        zone_config: Optional[Dict[str, object]] = None,
    ) -> None:
        self._cache = cache_registry or EpochCacheRegistry()
        if zone_config and "thickness_bands_mm" in zone_config:
            self._thickness_bands: Tuple[BandInterval, ...] = parse_band_intervals(
                zone_config["thickness_bands_mm"]  # type: ignore[arg-type]
            )
        else:
            self._thickness_bands = DEFAULT_THICKNESS_BANDS
        if zone_config and "width_bands_mm" in zone_config:
            self._width_bands: Tuple[BandInterval, ...] = parse_band_intervals(
                zone_config["width_bands_mm"]  # type: ignore[arg-type]
            )
        else:
            self._width_bands = DEFAULT_WIDTH_BANDS
        self._local_snapshots: Dict[str, ZoneSegmentSnapshot] = {}
        self._cache.register_hook(self.CACHE_NAMESPACE, self._on_epoch_invalidated)

    def _on_epoch_invalidated(self, new_epoch_id: str, new_config_hash: str) -> None:
        stale_keys = [
            kiln_id
            for kiln_id, snap in self._local_snapshots.items()
            if snap.epoch_id != new_epoch_id or snap.config_hash != new_config_hash
        ]
        for kiln_id in stale_keys:
            self._local_snapshots.pop(kiln_id, None)

    def invalidate_cache(self, new_epoch_id: str, new_config_hash: str) -> None:
        self._on_epoch_invalidated(new_epoch_id, new_config_hash)

    def compile_segment(
        self,
        kiln_id: str,
        epoch_id: str,
        config_hash: str,
        slots: Iterable[RibbonSlotEvent],
        fence: RevocationFence,
    ) -> ZoneSegmentSnapshot:
        snapshot = build_zone_segment(
            kiln_id=kiln_id,
            epoch_id=epoch_id,
            config_hash=config_hash,
            slots=slots,
            fence=fence,
            thickness_bands=self._thickness_bands,
            width_bands=self._width_bands,
        )
        self._local_snapshots[kiln_id] = snapshot
        return snapshot

    def compact_segment(
        self,
        base_snapshot: ZoneSegmentSnapshot,
        delta_slots: Iterable[RibbonSlotEvent],
        fence: RevocationFence,
        new_epoch_id: str,
        new_config_hash: str,
    ) -> ZoneSegmentSnapshot:
        snapshot = merge_segments_with_fence(
            base_snapshot=base_snapshot,
            delta_slots=delta_slots,
            fence=fence,
            new_epoch_id=new_epoch_id,
            new_config_hash=new_config_hash,
            thickness_bands=self._thickness_bands,
            width_bands=self._width_bands,
        )
        self._local_snapshots[snapshot.kiln_id] = snapshot
        return snapshot

    def lookup_candidates(
        self,
        snapshot: ZoneSegmentSnapshot,
        zone: str,
        thickness_mm: float,
        width_mm: int,
    ) -> SegmentLookupResult:
        zone_key = zone.strip().upper()
        thk_band = resolve_half_open_band(thickness_mm, self._thickness_bands)
        wid_band = resolve_half_open_band(float(width_mm), self._width_bands)
        query_digest = compute_config_hash(
            {
                "snapshot_digest": snapshot.snapshot_digest,
                "zone": zone_key,
                "thk_band": thk_band,
                "wid_band": wid_band,
            }
        )
        cached = self._cache.get(
            namespace=self.CACHE_NAMESPACE,
            epoch_id=snapshot.epoch_id,
            config_hash=snapshot.config_hash,
            upstream_digest=query_digest,
        )
        if cached is not None:
            return SegmentLookupResult(
                epoch_id=snapshot.epoch_id,
                config_hash=snapshot.config_hash,
                cache_hit=True,
                matched_postings=cached,
                thickness_band_id=thk_band,
                width_band_id=wid_band,
            )

        zone_ids = snapshot.zone_index.get(zone_key, frozenset())
        thk_ids = snapshot.thickness_index.get(thk_band, frozenset())
        wid_ids = snapshot.width_index.get(wid_band, frozenset())
        # Strict match first; fallback to same-zone slots if exact band intersection is empty
        strict_ids = zone_ids & thk_ids & wid_ids
        candidate_ids = strict_ids if strict_ids else zone_ids
        postings: Tuple[PostingEntry, ...] = tuple(
            snapshot.postings_by_slot[sid] for sid in sorted(candidate_ids)
        )
        self._cache.put(
            namespace=self.CACHE_NAMESPACE,
            epoch_id=snapshot.epoch_id,
            config_hash=snapshot.config_hash,
            upstream_digest=query_digest,
            value=postings,
        )
        return SegmentLookupResult(
            epoch_id=snapshot.epoch_id,
            config_hash=snapshot.config_hash,
            cache_hit=False,
            matched_postings=postings,
            thickness_band_id=thk_band,
            width_band_id=wid_band,
        )

    def resolve_thickness_band(self, thickness_mm: float) -> str:
        return resolve_half_open_band(thickness_mm, self._thickness_bands)

    def resolve_width_band(self, width_mm: int) -> str:
        return resolve_half_open_band(float(width_mm), self._width_bands)
