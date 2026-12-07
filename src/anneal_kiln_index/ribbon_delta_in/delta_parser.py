"""Parsing, UTC half-open interval normalization, monotonic deduplication, and quota splitting."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_DOWN
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from anneal_kiln_index.core import InvalidHalfOpenIntervalError, InvalidPayloadError

from .contracts import (
    HalfOpenUtcWindow,
    RibbonSlotEvent,
    VALID_DELTA_OPS,
    VALID_LEHR_ZONES,
    ZoneTonnageQuota,
)


def parse_utc_timestamp(raw: Any, field_name: str = "timestamp") -> Tuple[int, str]:
    """Parse ISO-8601 timestamp with Z or offset into integer UTC seconds and canonical ISO string."""
    if not isinstance(raw, str) or not raw.strip():
        raise InvalidPayloadError(f"Missing or empty timestamp field '{field_name}'", "ERR_MISSING_TIMESTAMP")
    text = raw.strip()
    if text.endswith("Z") or text.endswith("z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise InvalidPayloadError(f"Invalid ISO-8601 timestamp '{raw}' in '{field_name}'", "ERR_INVALID_TIMESTAMP") from exc
    if dt.tzinfo is None:
        raise InvalidPayloadError(
            f"Naive timestamp without timezone offset in '{field_name}': {raw}",
            "ERR_NAIVE_TIMESTAMP",
        )
    utc_dt = dt.astimezone(timezone.utc)
    return int(utc_dt.timestamp()), utc_dt.isoformat().replace("+00:00", "Z")


def build_half_open_window(start_raw: Any, end_raw: Any) -> HalfOpenUtcWindow:
    start_ts, start_iso = parse_utc_timestamp(start_raw, "window_start")
    end_ts, end_iso = parse_utc_timestamp(end_raw, "window_end")
    if end_ts <= start_ts:
        raise InvalidHalfOpenIntervalError(
            f"Half-open interval requires window_end ({end_iso}) > window_start ({start_iso})"
        )
    return HalfOpenUtcWindow(
        start_ts=start_ts,
        end_ts=end_ts,
        start_iso=start_iso,
        end_iso=end_iso,
    )


def _parse_finite_float(raw: Any, field_name: str, minimum: Optional[float] = None) -> float:
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise InvalidPayloadError(f"Invalid numeric value for '{field_name}': {raw!r}") from exc
    if not math.isfinite(val):
        raise InvalidPayloadError(f"Non-finite value for '{field_name}': {raw!r}", "ERR_NON_FINITE_VALUE")
    if minimum is not None and val < minimum:
        raise InvalidPayloadError(f"Field '{field_name}'={val} violates minimum {minimum}", "ERR_OUT_OF_BOUNDS")
    return val


def _parse_decimal_tonnage(raw: Any) -> Decimal:
    try:
        dec = Decimal(str(raw)).quantize(Decimal("0.001"))
    except (InvalidOperation, ValueError) as exc:
        raise InvalidPayloadError(f"Invalid decimal tonnage '{raw}'", "ERR_INVALID_TONNAGE") from exc
    if dec <= Decimal("0.000"):
        raise InvalidPayloadError(f"Tonnage must be positive, got {dec}", "ERR_INVALID_TONNAGE")
    return dec


def parse_ribbon_slot_event(raw: Dict[str, Any]) -> RibbonSlotEvent:
    """Validate and normalize a single raw delta payload into a RibbonSlotEvent."""
    if not isinstance(raw, dict):
        raise InvalidPayloadError("Delta payload must be a JSON object")
    required = ("seq", "slot_id", "kiln_id", "zone", "thickness_mm", "width_mm", "ramp_c_per_min", "tonnage")
    for key in required:
        if key not in raw:
            raise InvalidPayloadError(f"Missing required field '{key}'", "ERR_MISSING_FIELD")

    seq = raw["seq"]
    if not isinstance(seq, int) or isinstance(seq, bool) or seq < 0:
        raise InvalidPayloadError(f"Field 'seq' must be non-negative int, got {seq!r}", "ERR_INVALID_SEQ")

    slot_id = str(raw["slot_id"]).strip()
    kiln_id = str(raw["kiln_id"]).strip()
    if not slot_id or not kiln_id:
        raise InvalidPayloadError("Both 'slot_id' and 'kiln_id' must be non-empty", "ERR_EMPTY_IDENTIFIER")

    zone = str(raw["zone"]).strip().upper()
    if zone not in VALID_LEHR_ZONES:
        raise InvalidPayloadError(f"Unsupported kiln zone '{zone}', expected one of {VALID_LEHR_ZONES}", "ERR_INVALID_ZONE")

    op = str(raw.get("op", "UPSERT")).strip().upper()
    if op not in VALID_DELTA_OPS:
        raise InvalidPayloadError(f"Unsupported op '{op}', expected one of {VALID_DELTA_OPS}", "ERR_INVALID_OP")

    thickness_mm = _parse_finite_float(raw["thickness_mm"], "thickness_mm", minimum=0.1)
    width_raw = raw["width_mm"]
    if not isinstance(width_raw, int) or isinstance(width_raw, bool) or width_raw <= 0:
        raise InvalidPayloadError(f"Field 'width_mm' must be positive integer, got {width_raw!r}", "ERR_INVALID_WIDTH")

    ramp = _parse_finite_float(raw["ramp_c_per_min"], "ramp_c_per_min", minimum=0.01)
    target_temp = _parse_finite_float(raw.get("target_temp_c", 500.0), "target_temp_c", minimum=20.0)
    tonnage = _parse_decimal_tonnage(raw["tonnage"])
    window = build_half_open_window(raw.get("window_start"), raw.get("window_end"))

    exposure_rank = int(raw.get("exposure_rank", 1))
    if exposure_rank < 1:
        raise InvalidPayloadError("exposure_rank must be >= 1", "ERR_INVALID_EXPOSURE_RANK")

    raw_profile = raw.get("thermal_profile", [target_temp, target_temp - 15.0])
    if not isinstance(raw_profile, list) or not raw_profile:
        raise InvalidPayloadError("thermal_profile must be a non-empty float list", "ERR_INVALID_PROFILE")
    thermal_profile = tuple(_parse_finite_float(v, "thermal_profile[]") for v in raw_profile)

    raw_series = raw.get("sensor_series", [2.5, 2.6])
    if not isinstance(raw_series, list) or not raw_series:
        raise InvalidPayloadError("sensor_series must be a non-empty float list", "ERR_INVALID_SERIES")
    sensor_series = tuple(_parse_finite_float(v, "sensor_series[]") for v in raw_series)

    residual_stress = _parse_finite_float(raw.get("residual_stress_mpa", 3.0), "residual_stress_mpa", minimum=0.0)
    edge_bow = _parse_finite_float(raw.get("edge_bow_mm", 0.2), "edge_bow_mm", minimum=0.0)

    return RibbonSlotEvent(
        seq=seq,
        slot_id=slot_id,
        kiln_id=kiln_id,
        zone=zone,
        thickness_mm=thickness_mm,
        width_mm=width_raw,
        ramp_c_per_min=ramp,
        target_temp_c=target_temp,
        tonnage=tonnage,
        window=window,
        exposure_rank=exposure_rank,
        thermal_profile=thermal_profile,
        sensor_series=sensor_series,
        residual_stress_mpa=residual_stress,
        edge_bow_mm=edge_bow,
        op=op,
    )


def deduplicate_monotonic_events(
    events: Iterable[RibbonSlotEvent],
    existing_seq_by_slot: Optional[Dict[str, int]] = None,
) -> Tuple[List[RibbonSlotEvent], int]:
    """Keep only the highest monotonic seq per slot_id exceeding any existing committed seq."""
    watermarks = dict(existing_seq_by_slot or {})
    latest_by_slot: Dict[str, RibbonSlotEvent] = {}
    dropped = 0
    for event in events:
        floor_seq = watermarks.get(event.slot_id, -1)
        if event.seq <= floor_seq:
            dropped += 1
            continue
        prev = latest_by_slot.get(event.slot_id)
        if prev is not None:
            dropped += 1
            if event.seq > prev.seq:
                latest_by_slot[event.slot_id] = event
        else:
            latest_by_slot[event.slot_id] = event
    ordered = sorted(latest_by_slot.values(), key=lambda e: (e.seq, e.slot_id))
    return ordered, dropped


def partition_tonnage_by_windows(
    events: Sequence[RibbonSlotEvent],
    windows: Sequence[HalfOpenUtcWindow],
) -> List[Decimal]:
    """Sum tonnage into adjacent half-open [start, end) windows using start_ts membership without overlap."""
    totals = [Decimal("0.000") for _ in windows]
    for event in events:
        for idx, win in enumerate(windows):
            if win.contains(event.window.start_ts):
                totals[idx] += event.tonnage
                break
    return totals


def allocate_zone_tonnage_largest_remainder(
    total_tonnage: Decimal,
    zone_shares_bp: Dict[str, int],
    quantum: Decimal = Decimal("0.001"),
) -> List[ZoneTonnageQuota]:
    """Conserving allocation of total_tonnage across zones via Hamilton largest-remainder method."""
    if total_tonnage < Decimal("0.000"):
        raise InvalidPayloadError("total_tonnage cannot be negative", "ERR_INVALID_TONNAGE")
    total_bp = sum(zone_shares_bp.values())
    if total_bp <= 0:
        raise InvalidPayloadError("Sum of zone_shares_bp must be positive", "ERR_INVALID_QUOTA_SHARES")

    total_units = int((total_tonnage / quantum).to_integral_value(rounding=ROUND_DOWN))
    scaled: List[Tuple[str, int, Decimal, int]] = []
    allocated_units = 0
    for zone in sorted(zone_shares_bp):
        bp = zone_shares_bp[zone]
        exact = Decimal(total_units * bp) / Decimal(total_bp)
        floor_u = int(exact.to_integral_value(rounding=ROUND_DOWN))
        rem = exact - Decimal(floor_u)
        scaled.append((zone, floor_u, rem, bp))
        allocated_units += floor_u

    remainder_units = total_units - allocated_units
    by_rem = sorted(scaled, key=lambda item: (-item[2], item[0]))
    extra = {item[0]: 0 for item in scaled}
    for i in range(remainder_units):
        extra[by_rem[i % len(by_rem)][0]] += 1

    quotas: List[ZoneTonnageQuota] = []
    for zone, floor_u, _, bp in scaled:
        units = floor_u + extra[zone]
        quotas.append(
            ZoneTonnageQuota(
                zone=zone,
                allocated_tonnage=(Decimal(units) * quantum).quantize(quantum),
                share_bp=bp,
            )
        )
    return quotas
