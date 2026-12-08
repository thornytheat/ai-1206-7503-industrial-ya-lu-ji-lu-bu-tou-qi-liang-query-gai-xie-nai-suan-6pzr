"""Data contracts for filter cloth air permeability, aperture rating, and weave taxonomy."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class FlowBand(str, Enum):
    """Permeability regime buckets for plate-and-frame / chamber filter presses."""

    ULTRA_TIGHT = "ULTRA_TIGHT"
    TIGHT_CAKE = "TIGHT_CAKE"
    STANDARD_DEWATER = "STANDARD_DEWATER"
    HIGH_FLUX = "HIGH_FLUX"


class WeaveType(str, Enum):
    """Woven cloth interlacing structures."""

    TWILL = "TWILL"
    SATIN = "SATIN"
    PLAIN = "PLAIN"
    DOUBLE_LAYER = "DOUBLE_LAYER"
    UNKNOWN = "UNKNOWN"


class YarnForm(str, Enum):
    """Yarn filament structures affecting cake discharge and blinding resistance."""

    MONOFILAMENT = "MONOFILAMENT"
    MULTIFILAMENT = "MULTIFILAMENT"
    STAPLE = "STAPLE"
    MIXED = "MIXED"
    UNKNOWN = "UNKNOWN"


class AirPermUnitError(ValueError):
    """Raised when permeability, pressure, or aperture ratings violate physical bounds."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


@dataclass(frozen=True)
class PermeabilityMeasure:
    """Normalized filter cloth air permeability anchored at reference differential pressure 125 Pa."""

    raw_value: float
    raw_unit: str
    l_m2_s: float
    cfm_ft2_min: float
    pressure_pa: float
    flow_band: FlowBand

    def to_dict(self) -> dict[str, object]:
        return {
            "raw_value": self.raw_value,
            "raw_unit": self.raw_unit,
            "l_m2_s": round(self.l_m2_s, 4),
            "cfm_ft2_min": round(self.cfm_ft2_min, 4),
            "pressure_pa": self.pressure_pa,
            "flow_band": self.flow_band.value,
        }


@dataclass(frozen=True)
class ApertureMeasure:
    """Converted mesh count and nominal micron pore size."""

    raw_value: float
    raw_unit: str
    micron_um: float
    mesh_count: float
    precision_note: str

    def to_dict(self) -> dict[str, object]:
        return {
            "raw_value": self.raw_value,
            "raw_unit": self.raw_unit,
            "micron_um": round(self.micron_um, 2),
            "mesh_count": round(self.mesh_count, 2),
            "precision_note": self.precision_note,
        }


@dataclass(frozen=True)
class WeaveClassification:
    """Classified weave geometry and cake release characteristic."""

    weave_type: WeaveType
    yarn_form: YarnForm
    cake_release_score: float
    blinding_risk: str
    matched_aliases: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "weave_type": self.weave_type.value,
            "yarn_form": self.yarn_form.value,
            "cake_release_score": round(self.cake_release_score, 3),
            "blinding_risk": self.blinding_risk,
            "matched_aliases": list(self.matched_aliases),
        }


@dataclass(frozen=True)
class NormalizedClothSpec:
    """Unified physical specification extracted from parsed cloth query tokens."""

    polymer_family: str
    grade_code: str | None
    permeability: PermeabilityMeasure | None
    aperture: ApertureMeasure | None
    weave: WeaveClassification
    temperature_c: float | None = None
    ph_value: float | None = None
    warnings: tuple[str, ...] = ()
    metadata: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "polymer_family": self.polymer_family,
            "grade_code": self.grade_code,
            "permeability": self.permeability.to_dict() if self.permeability else None,
            "aperture": self.aperture.to_dict() if self.aperture else None,
            "weave": self.weave.to_dict(),
            "temperature_c": self.temperature_c,
            "ph_value": self.ph_value,
            "warnings": list(self.warnings),
        }
