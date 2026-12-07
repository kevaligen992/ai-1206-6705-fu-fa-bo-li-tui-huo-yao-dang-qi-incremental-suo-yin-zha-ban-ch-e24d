"""Atomic SQLite WAL epoch switch/rollback controller with config-hash invalidation propagation."""

from .contracts import (
    EpochPointerState,
    EpochTransitionResult,
    StageDagReport,
)
from .service import LehrEpochControlService

__all__ = [
    "EpochPointerState",
    "EpochTransitionResult",
    "LehrEpochControlService",
    "StageDagReport",
]
