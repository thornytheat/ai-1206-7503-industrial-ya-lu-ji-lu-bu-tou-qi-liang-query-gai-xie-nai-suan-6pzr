"""Shifted LogSumExp, temperature calibration, and Helmholtz free-energy OOD rejection facade."""

from .contracts import CalibratedCandidate, CalibrationConfig, CalibrationSummary
from .service import (
    FilterProbCalService,
    compute_ece,
    helmholtz_free_energy,
    shifted_logsumexp,
    shifted_softmax,
    verify_against_decimal_oracle,
)

__all__ = [
    "CalibratedCandidate",
    "CalibrationConfig",
    "CalibrationSummary",
    "FilterProbCalService",
    "compute_ece",
    "helmholtz_free_energy",
    "shifted_logsumexp",
    "shifted_softmax",
    "verify_against_decimal_oracle",
]
