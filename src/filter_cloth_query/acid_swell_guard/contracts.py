"""Data contracts for polymer acid-swelling checks and half-open UTC policy windows."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class GateDecision(str, Enum):
    """Chemical compatibility verdict for a filter cloth candidate."""

    ALLOW = "ALLOW"
    WARN = "WARN"
    BLOCK = "BLOCK"


class WindowOverlapError(ValueError):
    """Raised when strict policy loading detects overlapping active UTC intervals."""

    def __init__(self, conflicts: tuple[WindowOverlapConflict, ...]) -> None:
        self.conflicts = conflicts
        pairs = ", ".join(f"{c.window_a} vs {c.window_b}" for c in conflicts)
        super().__init__(f"[POLICY_WINDOW_OVERLAP] Overlapping UTC policy windows detected: {pairs}")


@dataclass(frozen=True)
class PolicyWindow:
    """Chemical policy effective across UTC half-open interval [start_utc, end_utc)."""

    policy_id: str
    version: int
    polymer_family: str
    ph_min: float
    ph_max: float
    max_temp_c: float
    start_utc: str
    end_utc: str
    action: str = "BLOCK"
    severity: str = "HIGH"

    def to_dict(self) -> dict[str, object]:
        return {
            "policy_id": self.policy_id,
            "version": self.version,
            "polymer_family": self.polymer_family,
            "ph_min": self.ph_min,
            "ph_max": self.ph_max,
            "max_temp_c": self.max_temp_c,
            "start_utc": self.start_utc,
            "end_utc": self.end_utc,
            "action": self.action,
            "severity": self.severity,
        }


@dataclass(frozen=True)
class WindowOverlapConflict:
    """Conflict diagnostic when two policy windows for the same polymer overlap in time and pH."""

    window_a: str
    window_b: str
    polymer_family: str
    overlap_start_utc: str
    overlap_end_utc: str

    def to_dict(self) -> dict[str, object]:
        return {
            "window_a": self.window_a,
            "window_b": self.window_b,
            "polymer_family": self.polymer_family,
            "overlap_start_utc": self.overlap_start_utc,
            "overlap_end_utc": self.overlap_end_utc,
        }


@dataclass(frozen=True)
class SwellAssessment:
    """Single candidate evaluation against polymer corrosion bounds and active policies."""

    candidate_id: str
    polymer_family: str
    slurry_ph: float
    slurry_temp_c: float
    eval_time_utc: str
    decision: GateDecision
    swelling_index: float
    reason_codes: tuple[str, ...]
    active_policy_ids: tuple[str, ...]
    config_hash: str

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "polymer_family": self.polymer_family,
            "slurry_ph": self.slurry_ph,
            "slurry_temp_c": self.slurry_temp_c,
            "eval_time_utc": self.eval_time_utc,
            "decision": self.decision.value,
            "swelling_index": round(self.swelling_index, 4),
            "reason_codes": list(self.reason_codes),
            "active_policy_ids": list(self.active_policy_ids),
            "config_hash": self.config_hash,
        }


@dataclass(frozen=True)
class RegimeGateResult:
    """Batch interception manifest separating approved cloths from acid-swelled mismatches."""

    approved: tuple[SwellAssessment, ...]
    intercepted: tuple[SwellAssessment, ...]
    overlap_conflicts: tuple[WindowOverlapConflict, ...]
    config_hash: str
    cache_hit: bool = False
    metadata: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "approved": [item.to_dict() for item in self.approved],
            "intercepted": [item.to_dict() for item in self.intercepted],
            "overlap_conflicts": [c.to_dict() for c in self.overlap_conflicts],
            "config_hash": self.config_hash,
            "cache_hit": self.cache_hit,
        }
