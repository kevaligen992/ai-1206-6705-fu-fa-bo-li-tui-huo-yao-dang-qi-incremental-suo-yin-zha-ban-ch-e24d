"""Epoch finite-state machine, slot hydration from WAL, and iterative Tarjan SCC DAG check."""

from __future__ import annotations

from decimal import Decimal
import json
from typing import Dict, List, Sequence, Set, Tuple

from anneal_kiln_index.core import (
    CyclicStageDependencyError,
    InvalidPayloadError,
    LehrWalStore,
    compute_config_hash,
)
from anneal_kiln_index.ribbon_delta_in.contracts import HalfOpenUtcWindow, RibbonSlotEvent

from .contracts import EpochPointerState, StageDagReport


DEFAULT_STAGE_EDGES: Dict[str, Tuple[str, ...]] = {
    "ribbon_delta_in": ("shatter_tombstone", "lehr_zone_seg"),
    "shatter_tombstone": ("lehr_zone_seg", "kiln_slot_seek", "anneal_journal"),
    "lehr_zone_seg": ("kiln_slot_seek", "anneal_journal"),
    "kiln_slot_seek": ("anneal_cal_rank", "candidate_credential"),
    "anneal_cal_rank": ("anneal_journal", "candidate_credential"),
    "candidate_credential": ("anneal_journal",),
    "anneal_journal": (),
}


def validate_stage_dag_iterative(stage_edges: Dict[str, Sequence[str]]) -> StageDagReport:
    """Iterative (non-recursive) Tarjan SCC & topological sort to detect cyclic stage dependencies."""
    nodes = sorted(set(stage_edges.keys()) | {dst for outs in stage_edges.values() for dst in outs})
    index_counter = 0
    indices: Dict[str, int] = {}
    lowlink: Dict[str, int] = {}
    on_stack: Set[str] = set()
    tarjan_stack: List[str] = []
    sccs: List[Tuple[str, ...]] = []

    for root in nodes:
        if root in indices:
            continue
        call_stack: List[Tuple[str, int]] = [(root, 0)]
        indices[root] = index_counter
        lowlink[root] = index_counter
        index_counter += 1
        tarjan_stack.append(root)
        on_stack.add(root)

        while call_stack:
            node, edge_idx = call_stack[-1]
            neighbors = list(stage_edges.get(node, ()))
            if edge_idx < len(neighbors):
                call_stack[-1] = (node, edge_idx + 1)
                nxt = neighbors[edge_idx]
                if nxt not in indices:
                    indices[nxt] = index_counter
                    lowlink[nxt] = index_counter
                    index_counter += 1
                    tarjan_stack.append(nxt)
                    on_stack.add(nxt)
                    call_stack.append((nxt, 0))
                elif nxt in on_stack:
                    lowlink[node] = min(lowlink[node], indices[nxt])
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    lowlink[parent] = min(lowlink[parent], lowlink[node])
                if lowlink[node] == indices[node]:
                    comp: List[str] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == node:
                            break
                    comp_sorted = tuple(sorted(comp))
                    sccs.append(comp_sorted)
                    has_self_loop = len(comp_sorted) == 1 and comp_sorted[0] in stage_edges.get(comp_sorted[0], ())
                    if len(comp_sorted) > 1 or has_self_loop:
                        raise CyclicStageDependencyError(list(comp_sorted) + [comp_sorted[0]])

    # Kahn topological ordering (guaranteed DAG here)
    in_deg: Dict[str, int] = {n: 0 for n in nodes}
    for src in nodes:
        for dst in stage_edges.get(src, ()):
            in_deg[dst] += 1
    queue = sorted(n for n, d in in_deg.items() if d == 0)
    topo: List[str] = []
    while queue:
        cur = queue.pop(0)
        topo.append(cur)
        for dst in sorted(stage_edges.get(cur, ())):
            in_deg[dst] -= 1
            if in_deg[dst] == 0:
                queue.append(dst)
                queue.sort()

    return StageDagReport(
        acyclic=True,
        topological_order=tuple(topo),
        sccs=tuple(sccs),
    )


def hydrate_slots_from_wal(store: LehrWalStore, kiln_id: str) -> List[RibbonSlotEvent]:
    """Reconstruct RibbonSlotEvent objects from persisted WAL rows."""
    rows = store.list_slot_records(kiln_id)
    events: List[RibbonSlotEvent] = []
    for r in rows:
        payload = json.loads(r["payload_json"])
        win = HalfOpenUtcWindow(
            start_ts=int(r["window_start_ts"]),
            end_ts=int(r["window_end_ts"]),
            start_iso=str(payload.get("window_start", "")),
            end_iso=str(payload.get("window_end", "")),
        )
        events.append(
            RibbonSlotEvent(
                seq=int(r["seq"]),
                slot_id=r["slot_id"],
                kiln_id=r["kiln_id"],
                zone=r["zone"],
                thickness_mm=float(r["thickness_mm"]),
                width_mm=int(r["width_mm"]),
                ramp_c_per_min=float(r["ramp_c_per_min"]),
                target_temp_c=float(r["target_temp_c"]),
                tonnage=Decimal(r["tonnage_dec"]),
                window=win,
                exposure_rank=int(r["exposure_rank"]),
                thermal_profile=tuple(float(v) for v in json.loads(r["thermal_profile_json"])),
                sensor_series=tuple(float(v) for v in json.loads(r["sensor_series_json"])),
                residual_stress_mpa=float(r["residual_stress_mpa"]),
                edge_bow_mm=float(r["edge_bow_mm"]),
                op=r["op"],
            )
        )
    return events


def compute_epoch_config_hash(
    zone_policy: Dict[str, object],
    cal_policy: Dict[str, object],
    epoch_id: str,
) -> str:
    return compute_config_hash(
        {
            "zone_policy": zone_policy,
            "cal_policy": cal_policy,
            "epoch_id": epoch_id,
        }
    )


def row_to_pointer_state(row: Dict[str, object]) -> EpochPointerState:
    if not row:
        raise InvalidPayloadError("Empty epoch row", "ERR_UNKNOWN_KILN")
    return EpochPointerState(
        kiln_id=str(row["kiln_id"]),
        active_epoch_id=str(row["active_epoch_id"]),
        epoch_version=int(row["epoch_version"]),  # type: ignore[arg-type]
        config_hash=str(row["config_hash"]),
        previous_epoch_id=str(row["previous_epoch_id"]) if row.get("previous_epoch_id") else None,
        updated_at_utc=str(row.get("updated_at_utc", "")),
    )
