"""Standard-library ThreadingHTTPServer and pure-Python request dispatcher for anneal_kiln_index."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from anneal_kiln_index.anneal_cal_rank import AnnealCalRankService
from anneal_kiln_index.anneal_journal import AnnealJournalService
from anneal_kiln_index.core import (
    EpochCacheRegistry,
    InvalidPayloadError,
    KilnIndexError,
    LehrWalStore,
    load_json_config,
)
from anneal_kiln_index.kiln_slot_seek import KilnSeekQuery, KilnSlotSeekService
from anneal_kiln_index.lehr_epoch_ctl import LehrEpochControlService
from anneal_kiln_index.lehr_zone_seg import LehrZoneSegmentService
from anneal_kiln_index.ribbon_delta_in import RibbonDeltaService
from anneal_kiln_index.shatter_tombstone import ShatterTombstoneService


ROUTE_MANIFEST = [
    {"method": "GET", "path": "/healthz", "description": "Service and WAL store health check"},
    {"method": "GET", "path": "/routes", "description": "Available JSON API routes"},
    {"method": "POST", "path": "/api/lehr/delta", "description": "Ingest ribbon annealing slot deltas"},
    {"method": "POST", "path": "/api/lehr/abort", "description": "Record shatter/roller-jam tombstone abort"},
    {"method": "POST", "path": "/api/lehr/epoch/switch", "description": "Atomic WAL epoch pointer switch"},
    {"method": "POST", "path": "/api/lehr/epoch/rollback", "description": "Atomic WAL shatter-abort rollback"},
    {"method": "POST", "path": "/api/lehr/search", "description": "Multi-path RRF+IPS seek and calibrated rank"},
    {"method": "GET", "path": "/api/lehr/journal", "description": "Fetch config-hash-bound voucher journal"},
]


def _default_config_dir() -> Path:
    env_dir = os.environ.get("AKI_CONFIG_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parents[2] / "configs"


class AnnealKilnApp:
    """In-process application wiring all 7 kiln indexing subsystems and SQLite WAL storage."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        config_dir: str | Path | None = None,
        journal_dir: str | Path | None = None,
        allow_memory_fallback: bool = True,
    ) -> None:
        resolved_db = Path(db_path or os.environ.get("AKI_DB_PATH", "/tmp/anneal_kiln.sqlite3"))
        resolved_cfg = Path(config_dir or _default_config_dir())
        self.journal_dir = Path(journal_dir or os.environ.get("AKI_JOURNAL_DIR", str(resolved_db.parent / "journals")))

        self.zone_policy = load_json_config(resolved_cfg / "kiln_zones.json")
        self.cal_policy = load_json_config(resolved_cfg / "cal_policy.json")

        self.store = LehrWalStore(resolved_db, allow_memory_fallback=allow_memory_fallback)
        self.cache = EpochCacheRegistry()

        self.delta_service = RibbonDeltaService(store=self.store)
        allowed_reasons = tuple(self.cal_policy.get("abort_reasons", ())) or (
            "SHATTER_THERMAL_SHOCK",
            "ROLLER_JAM_EDGE_CRACK",
            "CULLET_DROP_BLOCK",
            "TIN_BATH_DRAW_BREAK",
        )
        self.tombstone_service = ShatterTombstoneService(store=self.store, allowed_reasons=allowed_reasons)
        self.segment_service = LehrZoneSegmentService(cache_registry=self.cache, zone_config=self.zone_policy)
        self.seek_service = KilnSlotSeekService(
            segment_service=self.segment_service,
            cache_registry=self.cache,
            policy=self.cal_policy,
        )
        self.rank_service = AnnealCalRankService(cal_policy=self.cal_policy, zone_policy=self.zone_policy)
        self.journal_service = AnnealJournalService(store=self.store, cache_registry=self.cache)
        self.epoch_ctl = LehrEpochControlService(
            store=self.store,
            cache_registry=self.cache,
            segment_service=self.segment_service,
            seek_service=self.seek_service,
            tombstone_service=self.tombstone_service,
            journal_service=self.journal_service,
            zone_policy=self.zone_policy,
            cal_policy=self.cal_policy,
        )

    def close(self) -> None:
        self.store.close()

    def dispatch(
        self,
        method: str,
        raw_path: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query_params = parse_qs(parsed.query)
        upper_method = method.upper()

        try:
            if upper_method == "GET" and path == "/healthz":
                return 200, {
                    "status": "ok",
                    "service": "anneal_kiln_index",
                    "degraded_fallback": self.store.degraded_fallback,
                    "fallback_reason": self.store.fallback_reason,
                    "active_epoch_id": self.cache.active_epoch_id,
                    "active_config_hash": self.cache.active_config_hash,
                }
            if upper_method == "GET" and path == "/routes":
                return 200, {"routes": ROUTE_MANIFEST}
            if upper_method == "POST" and path == "/api/lehr/delta":
                return 200, self._handle_delta(payload)
            if upper_method == "POST" and path == "/api/lehr/abort":
                return 200, self._handle_abort(payload)
            if upper_method == "POST" and path == "/api/lehr/epoch/switch":
                return 200, self._handle_epoch_switch(payload)
            if upper_method == "POST" and path == "/api/lehr/epoch/rollback":
                return 200, self._handle_epoch_rollback(payload)
            if upper_method == "POST" and path == "/api/lehr/search":
                return 200, self._handle_search(payload)
            if upper_method == "GET" and path == "/api/lehr/journal":
                kiln_id = query_params.get("kiln_id", ["LINE_FLOAT_01"])[0]
                export_flag = query_params.get("export", ["false"])[0].lower() == "true"
                return 200, self._handle_journal(kiln_id=kiln_id, export_json=export_flag)
            return 404, {"error_code": "ERR_ROUTE_NOT_FOUND", "message": f"Unknown route {upper_method} {path}"}
        except KilnIndexError as exc:
            return exc.http_status, exc.to_dict()
        except (TypeError, ValueError, KeyError) as exc:
            return 400, {"error_code": "ERR_INVALID_PAYLOAD", "message": str(exc)}

    def _require_dict(self, payload: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if not isinstance(payload, dict):
            raise InvalidPayloadError("Request body must be a JSON object")
        return payload

    def _handle_delta(self, payload: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        data = self._require_dict(payload)
        kiln_id = str(data.get("kiln_id", "")).strip()
        if not kiln_id:
            raise InvalidPayloadError("Missing kiln_id", "ERR_MISSING_KILN_ID")
        pointer = self.epoch_ctl.get_or_init_pointer(kiln_id)
        report = self.delta_service.ingest_batch(
            kiln_id=kiln_id,
            raw_deltas=data.get("deltas"),  # type: ignore[arg-type]
            epoch_id=pointer.active_epoch_id,
            strict=bool(data.get("strict", True)),
        )
        return {
            "epoch_id": pointer.active_epoch_id,
            "epoch_version": pointer.epoch_version,
            "ingest_report": report.to_dict(),
        }

    def _handle_abort(self, payload: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        data = self._require_dict(payload)
        kiln_id = str(data.get("kiln_id", "")).strip()
        if not kiln_id:
            raise InvalidPayloadError("Missing kiln_id", "ERR_MISSING_KILN_ID")
        pointer = self.epoch_ctl.get_or_init_pointer(kiln_id)
        res = self.tombstone_service.record_aborts(
            kiln_id=kiln_id,
            raw_aborts=data.get("aborts"),  # type: ignore[arg-type]
            epoch_id=pointer.active_epoch_id,
        )
        return res

    def _handle_epoch_switch(self, payload: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        data = self._require_dict(payload)
        kiln_id = str(data.get("kiln_id", "")).strip()
        target_epoch = str(data.get("target_epoch_id", "")).strip()
        if "expected_version" not in data or not isinstance(data["expected_version"], int):
            raise InvalidPayloadError("expected_version integer is required", "ERR_MISSING_EXPECTED_VERSION")
        operator_id = str(data.get("operator_id", "SCHEDULER_OP"))
        export_path = data.get("export_path")
        result = self.epoch_ctl.switch_epoch(
            kiln_id=kiln_id,
            target_epoch_id=target_epoch,
            expected_version=data["expected_version"],
            operator_id=operator_id,
            export_path=export_path,
        )
        return result.to_dict()

    def _handle_epoch_rollback(self, payload: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        data = self._require_dict(payload)
        kiln_id = str(data.get("kiln_id", "")).strip()
        if "expected_version" not in data or not isinstance(data["expected_version"], int):
            raise InvalidPayloadError("expected_version integer is required", "ERR_MISSING_EXPECTED_VERSION")
        operator_id = str(data.get("operator_id", "SHATTER_GUARD"))
        reason = str(data.get("rollback_reason", "SHATTER_EMERGENCY_ROLLBACK"))
        target_epoch = data.get("target_epoch_id")
        export_path = data.get("export_path")
        result = self.epoch_ctl.rollback_epoch(
            kiln_id=kiln_id,
            expected_version=data["expected_version"],
            operator_id=operator_id,
            rollback_reason=reason,
            target_epoch_id=target_epoch,
            export_path=export_path,
        )
        return result.to_dict()

    def _handle_search(self, payload: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        data = self._require_dict(payload)
        kiln_id = str(data.get("kiln_id", "")).strip()
        zone = str(data.get("zone", "")).strip().upper()
        if not kiln_id or not zone:
            raise InvalidPayloadError("kiln_id and zone are required", "ERR_MISSING_SEARCH_PARAMS")
        for num_field in ("thickness_mm", "width_mm", "ramp_c_per_min"):
            if num_field not in data:
                raise InvalidPayloadError(f"Missing search field '{num_field}'", "ERR_MISSING_SEARCH_PARAMS")

        profile = data.get("desired_thermal_profile", [500.0, 480.0])
        if not isinstance(profile, list) or not profile:
            raise InvalidPayloadError("desired_thermal_profile must be a non-empty list", "ERR_INVALID_PROFILE")

        query = KilnSeekQuery(
            kiln_id=kiln_id,
            zone=zone,
            thickness_mm=float(data["thickness_mm"]),
            width_mm=int(data["width_mm"]),
            ramp_c_per_min=float(data["ramp_c_per_min"]),
            desired_thermal_profile=tuple(float(v) for v in profile),
            top_k=int(data.get("top_k", 5)),
            lexical_scale=float(data.get("lexical_scale", 1.0)),
        )
        snapshot = self.epoch_ctl.compile_active_snapshot(kiln_id)
        fence = self.tombstone_service.load_fence(kiln_id)
        seek_resp = self.seek_service.seek(
            snapshot=snapshot,
            query=query,
            fence=fence,
            strict_band_only=bool(data.get("strict_band_only", False)),
        )
        rank_report = self.rank_service.rank_seek_candidates(seek_resp.candidates)
        ood_probe = self.rank_service.check_ood_logits(
            logits=[2.8, 1.1, 0.2, -0.8],
            thickness_mm=query.thickness_mm,
            width_mm=query.width_mm,
            ramp=query.ramp_c_per_min,
        )
        return {
            "seek": seek_resp.to_dict(),
            "calibration_rank": rank_report.to_dict(),
            "query_envelope_check": ood_probe,
        }

    def _handle_journal(self, kiln_id: str, export_json: bool = False) -> Dict[str, Any]:
        pointer = self.epoch_ctl.get_or_init_pointer(kiln_id)
        view = self.journal_service.get_journal_view(
            kiln_id=kiln_id,
            epoch_id=pointer.active_epoch_id,
            config_hash=pointer.config_hash,
        )
        if export_json:
            export_res = self.journal_service.export_all_atomic(
                kiln_id=kiln_id,
                epoch_id=pointer.active_epoch_id,
                config_hash=pointer.config_hash,
                export_path=self.journal_dir / f"{kiln_id}_{pointer.active_epoch_id}.json",
            )
            view["export"] = export_res.to_dict()
        return view


def create_http_server(
    host: str,
    port: int,
    app: AnnealKilnApp,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to the given AnnealKilnApp."""

    class KilnRequestHandler(BaseHTTPRequestHandler):
        def _write_json(self, status_code: int, body: Dict[str, Any]) -> None:
            encoded = json.dumps(body, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            status_code, resp = app.dispatch("GET", self.path)
            self._write_json(status_code, resp)

        def do_POST(self) -> None:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                content_len = int(raw_len)
            except ValueError:
                self._write_json(400, {"error_code": "ERR_INVALID_CONTENT_LENGTH", "message": "Invalid Content-Length"})
                return
            raw_body = self.rfile.read(content_len) if content_len > 0 else b"{}"
            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._write_json(400, {"error_code": "ERR_MALFORMED_JSON", "message": str(exc)})
                return
            status_code, resp = app.dispatch("POST", self.path, payload)
            self._write_json(status_code, resp)

        def log_message(self, format: str, *args: object) -> None:
            return

    return ThreadingHTTPServer((host, port), KilnRequestHandler)


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run anneal_kiln_index HTTP server")
    parser.add_argument("--host", default=os.environ.get("AKI_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("AKI_PORT", "8000")))
    parser.add_argument("--db-path", default=os.environ.get("AKI_DB_PATH", "/app/data/anneal_kiln.sqlite3"))
    args = parser.parse_args(argv)

    app = AnnealKilnApp(db_path=args.db_path)
    srv = create_http_server(args.host, args.port, app)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        app.close()


if __name__ == "__main__":
    main()
