"""Data contracts for generation view vouchers, shatter-abort rollback vouchers, and atomic exports."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from typing import Any, Dict


class VoucherType(str, Enum):
    EPOCH_VIEW = "EPOCH_VIEW"
    SHATTER_ROLLBACK = "SHATTER_ROLLBACK"
    CANDIDATE_CREDENTIAL = "CANDIDATE_CREDENTIAL"
    CREDENTIAL_ADJUDICATION = "CREDENTIAL_ADJUDICATION"


@dataclass(frozen=True)
class AnnealVoucher:
    """Immutable audit voucher bound to a specific epoch_id and config_hash."""

    voucher_id: str
    kiln_id: str
    voucher_type: VoucherType
    epoch_id: str
    epoch_version: int
    config_hash: str
    total_tonnage: Decimal
    active_tonnage: Decimal
    tombstoned_tonnage: Decimal
    summary: Dict[str, Any]
    created_at_utc: str

    @property
    def is_tonnage_conserved(self) -> bool:
        return self.total_tonnage == (self.active_tonnage + self.tombstoned_tonnage)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "voucher_id": self.voucher_id,
            "kiln_id": self.kiln_id,
            "voucher_type": self.voucher_type.value,
            "epoch_id": self.epoch_id,
            "epoch_version": self.epoch_version,
            "config_hash": self.config_hash,
            "total_tonnage": str(self.total_tonnage),
            "active_tonnage": str(self.active_tonnage),
            "tombstoned_tonnage": str(self.tombstoned_tonnage),
            "tonnage_conserved": self.is_tonnage_conserved,
            "summary": self.summary,
            "created_at_utc": self.created_at_utc,
        }


@dataclass(frozen=True)
class JournalExportResult:
    """Outcome of exporting journal vouchers to an atomic JSON file."""

    kiln_id: str
    epoch_id: str
    config_hash: str
    voucher_count: int
    exported_path: str
    degraded_export: bool
    error_code: str = "OK"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kiln_id": self.kiln_id,
            "epoch_id": self.epoch_id,
            "config_hash": self.config_hash,
            "voucher_count": self.voucher_count,
            "exported_path": self.exported_path,
            "degraded_export": self.degraded_export,
            "error_code": self.error_code,
        }
