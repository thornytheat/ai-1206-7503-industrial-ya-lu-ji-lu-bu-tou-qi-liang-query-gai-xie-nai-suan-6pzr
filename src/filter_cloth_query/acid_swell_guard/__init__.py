"""Acid/alkali chemical swelling and UTC half-open window guard public facade."""

from .contracts import (
    GateDecision,
    PolicyWindow,
    RegimeGateResult,
    SwellAssessment,
    WindowOverlapConflict,
    WindowOverlapError,
)
from .service import AcidSwellGuardService, detect_window_overlaps, parse_utc_timestamp

__all__ = [
    "AcidSwellGuardService",
    "GateDecision",
    "PolicyWindow",
    "RegimeGateResult",
    "SwellAssessment",
    "WindowOverlapConflict",
    "WindowOverlapError",
    "detect_window_overlaps",
    "parse_utc_timestamp",
]
