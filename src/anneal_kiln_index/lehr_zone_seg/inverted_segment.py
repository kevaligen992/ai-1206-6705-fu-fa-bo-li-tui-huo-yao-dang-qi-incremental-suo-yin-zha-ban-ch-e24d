"""Inverted segment builder, half-open band resolution, and tombstone-safe compaction."""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

from anneal_kiln_index.core import InvalidHalfOpenIntervalError, compute_config_hash
from anneal_kiln_index.ribbon_delta_in.contracts import RibbonSlotEvent
from anneal_kiln_index.shatter_tombstone.contracts import RevocationFence

from .contracts import BandInterval, PostingEntry, ZoneSegmentSnapshot


DEFAULT_THICKNESS_BANDS: Tuple[BandInterval, ...] = (
    BandInterval("THK_ULTRA_THIN", 1.1, 3.0),
    BandInterval("THK_ARCH_STD", 3.0, 6.0),
    BandInterval("THK_HEAVY_FLOAT", 6.0, 12.0),
    BandInterval("THK_PLATE_MAX", 12.0, 22.0),
)

DEFAULT_WIDTH_BANDS: Tuple[BandInterval, ...] = (
    BandInterval("WID_NARROW", 1600.0, 2440.0),
    BandInterval("WID_STANDARD", 2440.0, 3300.0),
    BandInterval("WID_JUMBO", 3300.0, 4200.0),
)


def parse_band_intervals(raw_bands: Sequence[Dict[str, object]]) -> Tuple[BandInterval, ...]:
    """Validate and construct non-overlapping half-open dimension intervals."""
    parsed: List[BandInterval] = []
    for item in raw_bands:
        band_id = str(item["band_id"]).strip()
        start_v = float(item["start_mm"])
        end_v = float(item["end_mm"])
        if end_v <= start_v:
            raise InvalidHalfOpenIntervalError(f"Band {band_id} has invalid range [{start_v}, {end_v})")
        parsed.append(BandInterval(band_id=band_id, start_val=start_v, end_val=end_v))
    parsed.sort(key=lambda b: (b.start_val, b.end_val))
    for i in range(len(parsed) - 1):
        if parsed[i].end_val > parsed[i + 1].start_val:
            raise InvalidHalfOpenIntervalError(
                f"Overlapping dimension bands: {parsed[i].band_id} and {parsed[i + 1].band_id}"
            )
    return tuple(parsed)


def resolve_half_open_band(value: float, bands: Sequence[BandInterval]) -> str:
    """Resolve value into a unique half-open [start, end) band or 'OUT_OF_BAND'."""
    for band in bands:
        if band.contains(value):
            return band.band_id
    return "OUT_OF_BAND"


def build_zone_segment(
    kiln_id: str,
    epoch_id: str,
    config_hash: str,
    slots: Iterable[RibbonSlotEvent],
    fence: RevocationFence,
    thickness_bands: Sequence[BandInterval] = DEFAULT_THICKNESS_BANDS,
    width_bands: Sequence[BandInterval] = DEFAULT_WIDTH_BANDS,
) -> ZoneSegmentSnapshot:
    """Compile active RibbonSlotEvents into an immutable inverted segment excluding tombstones."""
    latest_by_slot: Dict[str, RibbonSlotEvent] = {}
    purged_count = 0
    for slot in slots:
        if slot.kiln_id != kiln_id:
            continue
        prev = latest_by_slot.get(slot.slot_id)
        if prev is None or slot.seq > prev.seq:
            latest_by_slot[slot.slot_id] = slot

    postings: Dict[str, PostingEntry] = {}
    zone_map: Dict[str, set[str]] = {}
    thk_map: Dict[str, set[str]] = {}
    wid_map: Dict[str, set[str]] = {}
    purged_zones: set[str] = set()

    for slot_id in sorted(latest_by_slot):
        slot = latest_by_slot[slot_id]
        if slot.op == "REVOKE" or fence.is_revoked(slot.slot_id, slot.seq):
            purged_count += 1
            purged_zones.add(slot.zone)
            continue
        thk_band = resolve_half_open_band(slot.thickness_mm, thickness_bands)
        wid_band = resolve_half_open_band(float(slot.width_mm), width_bands)
        entry = PostingEntry.from_slot(slot, thickness_band_id=thk_band, width_band_id=wid_band)
        postings[slot_id] = entry
        zone_map.setdefault(entry.zone, set()).add(slot_id)
        thk_map.setdefault(thk_band, set()).add(slot_id)
        wid_map.setdefault(wid_band, set()).add(slot_id)

    digest_payload = {
        "kiln_id": kiln_id,
        "epoch_id": epoch_id,
        "config_hash": config_hash,
        "slots": [(sid, postings[sid].seq) for sid in sorted(postings)],
        "revoked": sorted(fence.revoked_seq_by_slot.items()),
    }
    snapshot_digest = compute_config_hash(digest_payload)

    return ZoneSegmentSnapshot(
        kiln_id=kiln_id,
        epoch_id=epoch_id,
        config_hash=config_hash,
        snapshot_digest=snapshot_digest,
        postings_by_slot=postings,
        zone_index={k: frozenset(v) for k, v in zone_map.items()},
        thickness_index={k: frozenset(v) for k, v in thk_map.items()},
        width_index={k: frozenset(v) for k, v in wid_map.items()},
        purged_tombstone_count=purged_count,
        purged_zones=frozenset(purged_zones),
    )


def merge_segments_with_fence(
    base_snapshot: ZoneSegmentSnapshot,
    delta_slots: Iterable[RibbonSlotEvent],
    fence: RevocationFence,
    new_epoch_id: str,
    new_config_hash: str,
    thickness_bands: Sequence[BandInterval] = DEFAULT_THICKNESS_BANDS,
    width_bands: Sequence[BandInterval] = DEFAULT_WIDTH_BANDS,
) -> ZoneSegmentSnapshot:
    """Compact base segment + incremental delta slots while guaranteeing zero tombstone resurrection."""
    merged_by_slot: Dict[str, PostingEntry] = dict(base_snapshot.postings_by_slot)
    purged_count = base_snapshot.purged_tombstone_count
    purged_zones: set[str] = set(base_snapshot.purged_zones)

    for slot in delta_slots:
        if slot.kiln_id != base_snapshot.kiln_id:
            continue
        if slot.op == "REVOKE" or fence.is_revoked(slot.slot_id, slot.seq):
            if slot.slot_id in merged_by_slot:
                del merged_by_slot[slot.slot_id]
            purged_count += 1
            purged_zones.add(slot.zone)
            continue
        existing = merged_by_slot.get(slot.slot_id)
        if existing is not None and existing.seq >= slot.seq:
            continue
        thk_band = resolve_half_open_band(slot.thickness_mm, thickness_bands)
        wid_band = resolve_half_open_band(float(slot.width_mm), width_bands)
        merged_by_slot[slot.slot_id] = PostingEntry.from_slot(slot, thk_band, wid_band)

    surviving_postings: Dict[str, PostingEntry] = {}
    zone_map: Dict[str, set[str]] = {}
    thk_map: Dict[str, set[str]] = {}
    wid_map: Dict[str, set[str]] = {}

    for slot_id in sorted(merged_by_slot):
        entry = merged_by_slot[slot_id]
        if fence.is_revoked(entry.slot_id, entry.seq):
            purged_count += 1
            purged_zones.add(entry.zone)
            continue
        surviving_postings[slot_id] = entry
        zone_map.setdefault(entry.zone, set()).add(slot_id)
        thk_map.setdefault(entry.thickness_band_id, set()).add(slot_id)
        wid_map.setdefault(entry.width_band_id, set()).add(slot_id)

    snapshot_digest = compute_config_hash(
        {
            "kiln_id": base_snapshot.kiln_id,
            "epoch_id": new_epoch_id,
            "config_hash": new_config_hash,
            "slots": [(sid, surviving_postings[sid].seq) for sid in sorted(surviving_postings)],
            "revoked": sorted(fence.revoked_seq_by_slot.items()),
        }
    )

    return ZoneSegmentSnapshot(
        kiln_id=base_snapshot.kiln_id,
        epoch_id=new_epoch_id,
        config_hash=new_config_hash,
        snapshot_digest=snapshot_digest,
        postings_by_slot=surviving_postings,
        zone_index={k: frozenset(v) for k, v in zone_map.items()},
        thickness_index={k: frozenset(v) for k, v in thk_map.items()},
        width_index={k: frozenset(v) for k, v in wid_map.items()},
        purged_tombstone_count=purged_count,
        purged_zones=frozenset(purged_zones),
    )
