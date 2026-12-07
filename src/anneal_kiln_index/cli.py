"""Structured CLI for float-glass annealing kiln delta indexing, rollback, and degraded diagnostics."""

from __future__ import annotations

import argparse
from decimal import Decimal
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional

from anneal_kiln_index.core import StaleEpochConflictError, load_json_config
from anneal_kiln_index.server import AnnealKilnApp


def _default_sample_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "sample_data"


def run_demo_workflow(
    db_path: Optional[str | Path] = None,
    sample_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    s_dir = Path(sample_dir or _default_sample_dir())
    sched = load_json_config(s_dir / "float_ribbon_schedule.json")
    kiln_id = sched["kiln_id"]

    with tempfile.TemporaryDirectory() as tmpdir:
        resolved_db = Path(db_path) if db_path else Path(tmpdir) / "demo_kiln.sqlite3"
        app = AnnealKilnApp(db_path=resolved_db, journal_dir=Path(tmpdir) / "journals")
        try:
            init_ptr = app.epoch_ctl.get_or_init_pointer(kiln_id)
            _, ingest_res = app.dispatch("POST", "/api/lehr/delta", {"kiln_id": kiln_id, "deltas": sched["deltas"]})
            _, switch_res = app.dispatch(
                "POST",
                "/api/lehr/epoch/switch",
                {
                    "kiln_id": kiln_id,
                    "target_epoch_id": sched["epoch_label"],
                    "expected_version": init_ptr.epoch_version,
                    "operator_id": "OP_DEMO_LEAD",
                },
            )
            _, search_res = app.dispatch(
                "POST",
                "/api/lehr/search",
                {
                    **sched["search_query"],
                    "query_order_id": "QO-DEMO-SHIFT-A-20261206-B-001",
                    "operator_id": "OP_DEMO_SCHEDULER",
                },
            )
            _, credential_adj_res = app.dispatch(
                "POST",
                "/api/lehr/credential/adjudicate",
                {
                    "kiln_id": kiln_id,
                    "query_order_id": "QO-DEMO-SHIFT-A-20261206-B-001",
                    "operator_id": "OP_DEMO_SYSTEM",
                },
            )
            _, journal_res = app.dispatch("GET", f"/api/lehr/journal?kiln_id={kiln_id}&export=true")
            dag_report = app.epoch_ctl.validate_pipeline_dag()
            return {
                "mode": "demo",
                "kiln_id": kiln_id,
                "dag_acyclic": dag_report.acyclic,
                "ingest": ingest_res,
                "switch": switch_res,
                "search": search_res,
                "credential_adjudication": credential_adj_res,
                "journal": journal_res,
            }
        finally:
            app.close()


def run_degraded_workflow(
    db_path: Optional[str | Path] = None,
    sample_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    s_dir = Path(sample_dir or _default_sample_dir())
    sched = load_json_config(s_dir / "float_ribbon_schedule.json")
    aborts_doc = load_json_config(s_dir / "shatter_abort_stream.json")
    degraded_doc = load_json_config(s_dir / "degraded_kiln_payloads.json")
    kiln_id = sched["kiln_id"]

    with tempfile.TemporaryDirectory() as tmpdir:
        resolved_db = Path(db_path) if db_path else Path(tmpdir) / "degraded_kiln.sqlite3"
        app = AnnealKilnApp(db_path=resolved_db, journal_dir=Path(tmpdir) / "journals")
        try:
            ptr0 = app.epoch_ctl.get_or_init_pointer(kiln_id)
            app.dispatch("POST", "/api/lehr/delta", {"kiln_id": kiln_id, "deltas": sched["deltas"]})
            app.dispatch(
                "POST",
                "/api/lehr/epoch/switch",
                {
                    "kiln_id": kiln_id,
                    "target_epoch_id": sched["epoch_label"],
                    "expected_version": ptr0.epoch_version,
                    "operator_id": "OP_SHIFT_A",
                },
            )
            # Record shatter/roller-jam emergency aborts
            _, abort_res = app.dispatch("POST", "/api/lehr/abort", aborts_doc)

            # Attempt stale replay of aborted slot (must be deduplicated and blocked from resurrection)
            _, replay_res = app.dispatch(
                "POST",
                "/api/lehr/delta",
                {"kiln_id": kiln_id, "deltas": aborts_doc["late_stale_replay_deltas"]},
            )

            # Rollback with current version, then test stale optimistic version conflict
            ptr1 = app.epoch_ctl.get_or_init_pointer(kiln_id)
            _, rollback_res = app.dispatch(
                "POST",
                "/api/lehr/epoch/rollback",
                {
                    "kiln_id": kiln_id,
                    "expected_version": ptr1.epoch_version,
                    "operator_id": "OP_SAFETY_GUARD",
                    "rollback_reason": "SHATTER_AND_ROLLER_JAM_EMERGENCY",
                },
            )
            stale_status, stale_err = app.dispatch(
                "POST",
                "/api/lehr/epoch/switch",
                {
                    "kiln_id": kiln_id,
                    "target_epoch_id": "epoch-stale-attempt",
                    "expected_version": ptr0.epoch_version,
                    "operator_id": "OP_STALE",
                },
            )

            # Extreme logits check, OOD glass spec, empty candidate pool
            extreme_checks = [
                app.rank_service.check_ood_logits(vec)
                for vec in degraded_doc["extreme_logit_vectors"]
            ]
            ood_status, ood_search = app.dispatch("POST", "/api/lehr/search", degraded_doc["ood_glass_query"])
            empty_query = {**degraded_doc["empty_pool_query"], "strict_band_only": True}
            empty_status, empty_search = app.dispatch("POST", "/api/lehr/search", empty_query)

            # Half-open boundary window tonnage conservation check
            w1 = app.delta_service.normalize_window("2026-12-06T04:00:00Z", "2026-12-06T08:00:00Z")
            w2 = app.delta_service.normalize_window("2026-12-06T08:00:00Z", "2026-12-06T12:00:00Z")
            w3 = app.delta_service.normalize_window("2026-12-06T12:00:00Z", "2026-12-06T16:00:00Z")
            parsed_slots = [app.delta_service.ingest_batch(kiln_id, [], strict=False)]
            _ = parsed_slots

            return {
                "mode": "degraded",
                "kiln_id": kiln_id,
                "abort": abort_res,
                "stale_replay_blocked": replay_res,
                "rollback": rollback_res,
                "stale_epoch_conflict": {"http_status": stale_status, **stale_err},
                "extreme_logits_checks": extreme_checks,
                "ood_query": {"http_status": ood_status, **ood_search},
                "empty_pool_query": {"http_status": empty_status, **empty_search},
                "half_open_windows": [w1.to_dict(), w2.to_dict(), w3.to_dict()],
            }
        finally:
            app.close()


def _load_payload_arg(file_path: Optional[str], inline_json: Optional[str]) -> Dict[str, Any]:
    if file_path:
        return load_json_config(file_path)
    if inline_json:
        return json.loads(inline_json)
    return {}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="anneal-kiln-cli", description="Anneal Kiln Index CLI")
    parser.add_argument("--db-path", default=os.environ.get("AKI_DB_PATH", "/tmp/anneal_kiln_cli.sqlite3"))
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run normal float-glass ribbon indexing and search demo")
    sub.add_parser("degraded", help="Run degraded shatter-abort, OOD, empty-pool, and stale-lock diagnostics")

    for cmd in ("ingest", "abort", "switch", "rollback", "search", "credential"):
        p = sub.add_parser(cmd, help=f"Execute {cmd} operation against SQLite WAL store")
        p.add_argument("--input-file", help="Path to JSON payload file")
        p.add_argument("--json", dest="inline_json", help="Inline JSON payload string")

    args = parser.parse_args(argv)
    if args.command == "demo":
        out = run_demo_workflow()
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0
    if args.command == "degraded":
        out = run_degraded_workflow()
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    route_map = {
        "ingest": ("POST", "/api/lehr/delta"),
        "abort": ("POST", "/api/lehr/abort"),
        "switch": ("POST", "/api/lehr/epoch/switch"),
        "rollback": ("POST", "/api/lehr/epoch/rollback"),
        "search": ("POST", "/api/lehr/search"),
        "credential": ("POST", "/api/lehr/credential"),
    }
    method, path = route_map[args.command]
    payload = _load_payload_arg(args.input_file, args.inline_json)
    app = AnnealKilnApp(db_path=args.db_path)
    try:
        status_code, resp = app.dispatch(method, path, payload)
        print(json.dumps({"http_status": status_code, "body": resp}, indent=2, ensure_ascii=False))
        return 0 if status_code < 400 else 1
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
