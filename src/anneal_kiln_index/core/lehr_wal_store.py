"""SQLite WAL storage, optimistic epoch pointer locking, atomic JSON export, and config-hash cache invalidation."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import threading
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


class KilnIndexError(Exception):
    """Base error carrying a structured domain error code."""

    def __init__(self, error_code: str, message: str, http_status: int = 400) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.http_status = http_status

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error_code": self.error_code,
            "message": self.message,
        }


class InvalidPayloadError(KilnIndexError):
    def __init__(self, message: str, error_code: str = "ERR_INVALID_PAYLOAD") -> None:
        super().__init__(error_code=error_code, message=message, http_status=400)


class InvalidHalfOpenIntervalError(KilnIndexError):
    def __init__(self, message: str) -> None:
        super().__init__(error_code="ERR_INVALID_HALF_OPEN_INTERVAL", message=message, http_status=400)


class StaleEpochConflictError(KilnIndexError):
    def __init__(self, kiln_id: str, expected_version: int, actual_version: int) -> None:
        super().__init__(
            error_code="ERR_STALE_EPOCH_VERSION",
            message=(
                f"Optimistic lock rejected switch for kiln={kiln_id}: "
                f"expected_version={expected_version}, actual_version={actual_version}"
            ),
            http_status=409,
        )
        self.kiln_id = kiln_id
        self.expected_version = expected_version
        self.actual_version = actual_version


class PersistenceFallbackError(KilnIndexError):
    def __init__(self, message: str) -> None:
        super().__init__(error_code="ERR_PERSISTENCE_UNWRITABLE", message=message, http_status=500)


class CyclicStageDependencyError(KilnIndexError):
    def __init__(self, cycle_path: List[str]) -> None:
        super().__init__(
            error_code="ERR_CYCLIC_STAGE_DEPENDENCY",
            message=f"Cyclic dependency detected in pipeline stages: {' -> '.join(cycle_path)}",
            http_status=400,
        )
        self.cycle_path = cycle_path


def compute_config_hash(payload: Any) -> str:
    """Compute canonical SHA-256 hex digest (first 16 chars) for config/policy objects."""
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]


def load_json_config(path: str | Path) -> Dict[str, Any]:
    target = Path(path)
    if not target.is_file():
        raise InvalidPayloadError(f"Config file not found: {target}", error_code="ERR_CONFIG_NOT_FOUND")
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InvalidPayloadError(f"Failed to parse config {target}: {exc}", error_code="ERR_CONFIG_INVALID") from exc


def atomic_write_json(target_path: str | Path, payload: Any) -> Path:
    """Write JSON atomically via NamedTemporaryFile in target directory + os.replace."""
    dest = Path(target_path)
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(dest.parent),
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(encoded)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, dest)
        return dest
    except OSError as exc:
        raise PersistenceFallbackError(f"Atomic JSON export failed at {dest}: {exc}") from exc


class EpochCacheRegistry:
    """Thread-safe cache registry bound to (namespace, epoch_id, config_hash, upstream_digest)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: Dict[str, Dict[Tuple[str, str, str], Any]] = {}
        self._hooks: Dict[str, List[Callable[[str, str], None]]] = {}
        self._active_config_hash: str = "init-000000000000"
        self._active_epoch_id: str = "epoch-0"
        self._invalidation_log: List[Dict[str, Any]] = []

    @property
    def active_config_hash(self) -> str:
        with self._lock:
            return self._active_config_hash

    @property
    def active_epoch_id(self) -> str:
        with self._lock:
            return self._active_epoch_id

    def register_hook(self, namespace: str, callback: Callable[[str, str], None]) -> None:
        with self._lock:
            self._hooks.setdefault(namespace, []).append(callback)

    def get(
        self,
        namespace: str,
        epoch_id: str,
        config_hash: str,
        upstream_digest: str,
    ) -> Optional[Any]:
        with self._lock:
            if config_hash != self._active_config_hash or epoch_id != self._active_epoch_id:
                return None
            ns_cache = self._entries.get(namespace, {})
            return ns_cache.get((epoch_id, config_hash, upstream_digest))

    def put(
        self,
        namespace: str,
        epoch_id: str,
        config_hash: str,
        upstream_digest: str,
        value: Any,
    ) -> None:
        with self._lock:
            ns_cache = self._entries.setdefault(namespace, {})
            ns_cache[(epoch_id, config_hash, upstream_digest)] = value

    def propagate_invalidation(
        self,
        new_epoch_id: str,
        new_config_hash: str,
        namespaces: Optional[List[str]] = None,
    ) -> Dict[str, int]:
        with self._lock:
            self._active_epoch_id = new_epoch_id
            self._active_config_hash = new_config_hash
            targets = namespaces if namespaces is not None else sorted(set(self._entries) | set(self._hooks))
            evicted: Dict[str, int] = {}
            for ns in targets:
                removed = len(self._entries.pop(ns, {}))
                evicted[ns] = removed
                for hook in self._hooks.get(ns, []):
                    hook(new_epoch_id, new_config_hash)
            self._invalidation_log.append(
                {
                    "epoch_id": new_epoch_id,
                    "config_hash": new_config_hash,
                    "evicted": evicted,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                }
            )
            return evicted

    def invalidation_history(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._invalidation_log)


class LehrWalStore:
    """SQLite WAL persistence store with optimistic epoch locking and fallback diagnostics."""

    def __init__(self, db_path: str | Path, allow_memory_fallback: bool = True) -> None:
        self.db_path = Path(db_path)
        self.lock = threading.RLock()
        self.degraded_fallback = False
        self.fallback_reason: Optional[str] = None
        self._conn = self._open_connection(allow_memory_fallback=allow_memory_fallback)
        self._init_schema()

    def _open_connection(self, allow_memory_fallback: bool) -> sqlite3.Connection:
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.db_path), check_same_thread=False, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            return conn
        except (OSError, sqlite3.Error) as exc:
            if not allow_memory_fallback:
                raise PersistenceFallbackError(f"Unable to initialize SQLite WAL at {self.db_path}: {exc}") from exc
            self.degraded_fallback = True
            self.fallback_reason = str(exc)
            conn = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
            conn.row_factory = sqlite3.Row
            return conn

    def _init_schema(self) -> None:
        with self.lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS lehr_epochs (
                    kiln_id TEXT PRIMARY KEY,
                    active_epoch_id TEXT NOT NULL,
                    epoch_version INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    previous_epoch_id TEXT,
                    updated_at_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS lehr_epoch_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kiln_id TEXT NOT NULL,
                    epoch_id TEXT NOT NULL,
                    epoch_version INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    action TEXT NOT NULL,
                    operator_id TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS lehr_slot_records (
                    kiln_id TEXT NOT NULL,
                    slot_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    epoch_id TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    thickness_mm REAL NOT NULL,
                    width_mm INTEGER NOT NULL,
                    ramp_c_per_min REAL NOT NULL,
                    target_temp_c REAL NOT NULL,
                    tonnage_dec TEXT NOT NULL,
                    window_start_ts INTEGER NOT NULL,
                    window_end_ts INTEGER NOT NULL,
                    exposure_rank INTEGER NOT NULL,
                    thermal_profile_json TEXT NOT NULL,
                    sensor_series_json TEXT NOT NULL,
                    residual_stress_mpa REAL NOT NULL,
                    edge_bow_mm REAL NOT NULL,
                    op TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY (kiln_id, slot_id)
                );
                CREATE TABLE IF NOT EXISTS shatter_tombstones (
                    kiln_id TEXT NOT NULL,
                    slot_id TEXT NOT NULL,
                    tombstone_seq INTEGER NOT NULL,
                    zone TEXT NOT NULL,
                    reason_code TEXT NOT NULL,
                    cullet_tonnage_dec TEXT NOT NULL,
                    abort_utc TEXT NOT NULL,
                    operator_id TEXT NOT NULL,
                    epoch_id TEXT NOT NULL,
                    PRIMARY KEY (kiln_id, slot_id)
                );
                CREATE TABLE IF NOT EXISTS anneal_vouchers (
                    voucher_id TEXT PRIMARY KEY,
                    kiln_id TEXT NOT NULL,
                    voucher_type TEXT NOT NULL,
                    epoch_id TEXT NOT NULL,
                    epoch_version INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    total_tonnage_dec TEXT NOT NULL,
                    active_tonnage_dec TEXT NOT NULL,
                    tombstoned_tonnage_dec TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                );
                """
            )

    def close(self) -> None:
        with self.lock:
            self._conn.close()

    def ensure_epoch(self, kiln_id: str, config_hash: str) -> Dict[str, Any]:
        with self.lock:
            row = self._conn.execute(
                "SELECT * FROM lehr_epochs WHERE kiln_id = ?", (kiln_id,)
            ).fetchone()
            if row is not None:
                return dict(row)
            now_utc = datetime.now(timezone.utc).isoformat()
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO lehr_epochs
                        (kiln_id, active_epoch_id, epoch_version, config_hash, previous_epoch_id, updated_at_utc)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (kiln_id, "epoch-0", 1, config_hash, None, now_utc),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            row = self._conn.execute(
                "SELECT * FROM lehr_epochs WHERE kiln_id = ?", (kiln_id,)
            ).fetchone()
            return dict(row)

    def get_epoch(self, kiln_id: str) -> Optional[Dict[str, Any]]:
        with self.lock:
            row = self._conn.execute(
                "SELECT * FROM lehr_epochs WHERE kiln_id = ?", (kiln_id,)
            ).fetchone()
            return dict(row) if row is not None else None

    def compare_and_swap_epoch(
        self,
        kiln_id: str,
        target_epoch_id: str,
        expected_version: int,
        new_config_hash: str,
        action: str,
        operator_id: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Atomically advance or roll back epoch pointer using BEGIN IMMEDIATE optimistic lock."""
        now_utc = datetime.now(timezone.utc).isoformat()
        with self.lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                current = self._conn.execute(
                    "SELECT * FROM lehr_epochs WHERE kiln_id = ?", (kiln_id,)
                ).fetchone()
                if current is None:
                    raise InvalidPayloadError(f"Unknown kiln_id: {kiln_id}", error_code="ERR_UNKNOWN_KILN")
                actual_version = int(current["epoch_version"])
                if actual_version != expected_version:
                    self._conn.execute("ROLLBACK")
                    raise StaleEpochConflictError(
                        kiln_id=kiln_id,
                        expected_version=expected_version,
                        actual_version=actual_version,
                    )
                new_version = actual_version + 1
                prev_epoch = current["active_epoch_id"]
                cur = self._conn.execute(
                    """
                    UPDATE lehr_epochs
                       SET active_epoch_id = ?,
                           epoch_version = ?,
                           config_hash = ?,
                           previous_epoch_id = ?,
                           updated_at_utc = ?
                     WHERE kiln_id = ? AND epoch_version = ?
                    """,
                    (
                        target_epoch_id,
                        new_version,
                        new_config_hash,
                        prev_epoch,
                        now_utc,
                        kiln_id,
                        expected_version,
                    ),
                )
                if cur.rowcount != 1:
                    self._conn.execute("ROLLBACK")
                    raise StaleEpochConflictError(kiln_id, expected_version, actual_version)
                self._conn.execute(
                    """
                    INSERT INTO lehr_epoch_history
                        (kiln_id, epoch_id, epoch_version, config_hash, action, operator_id, created_at_utc, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        kiln_id,
                        target_epoch_id,
                        new_version,
                        new_config_hash,
                        action,
                        operator_id,
                        now_utc,
                        json.dumps(metadata or {}, sort_keys=True),
                    ),
                )
                self._conn.execute("COMMIT")
            except StaleEpochConflictError:
                raise
            except Exception:
                try:
                    self._conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            updated = self._conn.execute(
                "SELECT * FROM lehr_epochs WHERE kiln_id = ?", (kiln_id,)
            ).fetchone()
            return dict(updated)

    def upsert_slot_record(self, slot: Dict[str, Any], epoch_id: str) -> bool:
        """Persist slot only if incoming seq is strictly greater than stored seq."""
        with self.lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT seq FROM lehr_slot_records WHERE kiln_id = ? AND slot_id = ?",
                    (slot["kiln_id"], slot["slot_id"]),
                ).fetchone()
                if existing is not None and int(existing["seq"]) >= int(slot["seq"]):
                    self._conn.execute("ROLLBACK")
                    return False
                self._conn.execute(
                    """
                    INSERT INTO lehr_slot_records (
                        kiln_id, slot_id, seq, epoch_id, zone, thickness_mm, width_mm,
                        ramp_c_per_min, target_temp_c, tonnage_dec, window_start_ts,
                        window_end_ts, exposure_rank, thermal_profile_json,
                        sensor_series_json, residual_stress_mpa, edge_bow_mm, op, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(kiln_id, slot_id) DO UPDATE SET
                        seq = excluded.seq,
                        epoch_id = excluded.epoch_id,
                        zone = excluded.zone,
                        thickness_mm = excluded.thickness_mm,
                        width_mm = excluded.width_mm,
                        ramp_c_per_min = excluded.ramp_c_per_min,
                        target_temp_c = excluded.target_temp_c,
                        tonnage_dec = excluded.tonnage_dec,
                        window_start_ts = excluded.window_start_ts,
                        window_end_ts = excluded.window_end_ts,
                        exposure_rank = excluded.exposure_rank,
                        thermal_profile_json = excluded.thermal_profile_json,
                        sensor_series_json = excluded.sensor_series_json,
                        residual_stress_mpa = excluded.residual_stress_mpa,
                        edge_bow_mm = excluded.edge_bow_mm,
                        op = excluded.op,
                        payload_json = excluded.payload_json
                    """,
                    (
                        slot["kiln_id"],
                        slot["slot_id"],
                        int(slot["seq"]),
                        epoch_id,
                        slot["zone"],
                        float(slot["thickness_mm"]),
                        int(slot["width_mm"]),
                        float(slot["ramp_c_per_min"]),
                        float(slot["target_temp_c"]),
                        str(Decimal(str(slot["tonnage"]))),
                        int(slot["window_start_ts"]),
                        int(slot["window_end_ts"]),
                        int(slot["exposure_rank"]),
                        json.dumps(slot["thermal_profile"]),
                        json.dumps(slot["sensor_series"]),
                        float(slot["residual_stress_mpa"]),
                        float(slot["edge_bow_mm"]),
                        slot["op"],
                        json.dumps(slot, sort_keys=True),
                    ),
                )
                self._conn.execute("COMMIT")
                return True
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def list_slot_records(self, kiln_id: str) -> List[Dict[str, Any]]:
        with self.lock:
            rows = self._conn.execute(
                "SELECT * FROM lehr_slot_records WHERE kiln_id = ? ORDER BY seq ASC", (kiln_id,)
            ).fetchall()
            return [dict(r) for r in rows]

    def upsert_tombstone(self, record: Dict[str, Any], epoch_id: str) -> bool:
        with self.lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT tombstone_seq FROM shatter_tombstones WHERE kiln_id = ? AND slot_id = ?",
                    (record["kiln_id"], record["slot_id"]),
                ).fetchone()
                if existing is not None and int(existing["tombstone_seq"]) > int(record["tombstone_seq"]):
                    self._conn.execute("ROLLBACK")
                    return False
                self._conn.execute(
                    """
                    INSERT INTO shatter_tombstones (
                        kiln_id, slot_id, tombstone_seq, zone, reason_code,
                        cullet_tonnage_dec, abort_utc, operator_id, epoch_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(kiln_id, slot_id) DO UPDATE SET
                        tombstone_seq = MAX(shatter_tombstones.tombstone_seq, excluded.tombstone_seq),
                        zone = excluded.zone,
                        reason_code = excluded.reason_code,
                        cullet_tonnage_dec = excluded.cullet_tonnage_dec,
                        abort_utc = excluded.abort_utc,
                        operator_id = excluded.operator_id,
                        epoch_id = excluded.epoch_id
                    """,
                    (
                        record["kiln_id"],
                        record["slot_id"],
                        int(record["tombstone_seq"]),
                        record["zone"],
                        record["reason_code"],
                        str(Decimal(str(record["cullet_tonnage"]))),
                        record["abort_utc"],
                        record["operator_id"],
                        epoch_id,
                    ),
                )
                self._conn.execute("COMMIT")
                return True
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def list_tombstones(self, kiln_id: str) -> List[Dict[str, Any]]:
        with self.lock:
            rows = self._conn.execute(
                "SELECT * FROM shatter_tombstones WHERE kiln_id = ? ORDER BY tombstone_seq ASC",
                (kiln_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def save_voucher(self, voucher: Dict[str, Any]) -> None:
        with self.lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO anneal_vouchers (
                        voucher_id, kiln_id, voucher_type, epoch_id, epoch_version,
                        config_hash, total_tonnage_dec, active_tonnage_dec,
                        tombstoned_tonnage_dec, summary_json, created_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        voucher["voucher_id"],
                        voucher["kiln_id"],
                        voucher["voucher_type"],
                        voucher["epoch_id"],
                        int(voucher["epoch_version"]),
                        voucher["config_hash"],
                        str(voucher["total_tonnage_dec"]),
                        str(voucher["active_tonnage_dec"]),
                        str(voucher["tombstoned_tonnage_dec"]),
                        json.dumps(voucher["summary"], sort_keys=True),
                        voucher["created_at_utc"],
                    ),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def list_vouchers(self, kiln_id: str) -> List[Dict[str, Any]]:
        with self.lock:
            rows = self._conn.execute(
                "SELECT * FROM anneal_vouchers WHERE kiln_id = ? ORDER BY created_at_utc ASC, voucher_id ASC",
                (kiln_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_epoch_history(self, kiln_id: str) -> List[Dict[str, Any]]:
        with self.lock:
            rows = self._conn.execute(
                "SELECT * FROM lehr_epoch_history WHERE kiln_id = ? ORDER BY id ASC",
                (kiln_id,),
            ).fetchall()
            return [dict(r) for r in rows]
