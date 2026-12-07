"""Inverted segment index partitioning lehr kiln capacity by zone, thickness, and width bands."""

from .contracts import (
    BandInterval,
    PostingEntry,
    SegmentLookupResult,
    ZoneSegmentSnapshot,
)
from .service import LehrZoneSegmentService

__all__ = [
    "BandInterval",
    "LehrZoneSegmentService",
    "PostingEntry",
    "SegmentLookupResult",
    "ZoneSegmentSnapshot",
]
