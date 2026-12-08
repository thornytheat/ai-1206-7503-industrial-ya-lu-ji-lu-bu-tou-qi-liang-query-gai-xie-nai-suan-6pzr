"""Contracts for logit probability calibration and free-energy OOD detection."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class CalibrationConfig:
    """Temperature scaling and Helmholtz free-energy rejection parameters."""

    temperature: float = 1.35
    energy_threshold: float = -1.8
    min_confidence: float = 0.36
    max_logit_clamp: float = 1e6


@dataclass(frozen=True)
class CalibratedCandidate:
    """Calibrated probability and OOD rejection decision for a candidate filter cloth."""

    candidate_id: str
    raw_logit: float
    calibrated_prob: float
    free_energy: float
    is_ood: bool
    decision: str

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "raw_logit": round(self.raw_logit, 6),
            "calibrated_prob": round(self.calibrated_prob, 8),
            "free_energy": round(self.free_energy, 6),
            "is_ood": self.is_ood,
            "decision": self.decision,
        }


@dataclass(frozen=True)
class CalibrationSummary:
    """Full calibration output with Decimal parity check and OOD verdict."""

    temperature: float
    log_partition: float
    free_energy: float
    ood_rejected: bool
    ood_reason: str
    candidates: tuple[CalibratedCandidate, ...]
    max_decimal_error: float
    ece_before: float | None = None
    ece_after: float | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "temperature": round(self.temperature, 6),
            "log_partition": round(self.log_partition, 8),
            "free_energy": round(self.free_energy, 6),
            "ood_rejected": self.ood_rejected,
            "ood_reason": self.ood_reason,
            "candidates": [c.to_dict() for c in self.candidates],
            "max_decimal_error": self.max_decimal_error,
            "ece_before": self.ece_before,
            "ece_after": self.ece_after,
        }
