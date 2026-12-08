"""Physical unit conversion and weave classification for industrial filter press cloths."""

from __future__ import annotations

import math
import re
from decimal import Decimal, ROUND_HALF_UP

from filter_cloth_query.cloth_query_parser.contracts import ParsedClothToken, TokenKind

from .contracts import (
    AirPermUnitError,
    ApertureMeasure,
    FlowBand,
    NormalizedClothSpec,
    PermeabilityMeasure,
    WeaveClassification,
    WeaveType,
    YarnForm,
)

CFM_TO_LM2S_DECIMAL = Decimal("5.08000")
M3_M2_MIN_TO_LM2S = Decimal("1000") / Decimal("60")
DEFAULT_PRESSURE_PA = 125.0

MESH_MICRON_ANCHORS: tuple[tuple[float, float], ...] = (
    (20.0, 850.0),
    (40.0, 425.0),
    (60.0, 250.0),
    (80.0, 180.0),
    (100.0, 150.0),
    (120.0, 125.0),
    (150.0, 106.0),
    (200.0, 75.0),
    (250.0, 61.0),
    (300.0, 48.0),
    (400.0, 38.0),
    (500.0, 25.0),
    (600.0, 23.0),
    (800.0, 18.0),
    (1000.0, 13.0),
    (1200.0, 10.0),
)

POLYMER_ALIAS_MAP: dict[str, str] = {
    "PP": "PP",
    "丙纶": "PP",
    "聚丙烯": "PP",
    "PET": "PET",
    "涤纶": "PET",
    "聚酯": "PET",
    "PA": "PA",
    "锦纶": "PA",
    "尼龙": "PA",
    "PTFE": "PTFE",
    "特氟龙": "PTFE",
    "PVDF": "PVDF",
}

GRADE_DEFAULT_POLYMER: dict[str, tuple[str, WeaveType, YarnForm]] = {
    "750B": ("PP", WeaveType.TWILL, YarnForm.MULTIFILAMENT),
    "750A": ("PP", WeaveType.PLAIN, YarnForm.MULTIFILAMENT),
    "750AB": ("PP", WeaveType.TWILL, YarnForm.MULTIFILAMENT),
    "621": ("PET", WeaveType.TWILL, YarnForm.STAPLE),
    "108": ("PA", WeaveType.TWILL, YarnForm.MONOFILAMENT),
    "901": ("PTFE", WeaveType.SATIN, YarnForm.MULTIFILAMENT),
}


def cfm_to_l_m2_s(cfm_value: float, pressure_pa: float = DEFAULT_PRESSURE_PA) -> float:
    """Convert ft^3/(ft^2*min) permeability to L/(m^2*s) normalized to 125 Pa."""
    if not math.isfinite(cfm_value) or cfm_value <= 0.0:
        raise AirPermUnitError("NON_POSITIVE_PERMEABILITY", f"CFM value must be positive finite, got {cfm_value}")
    if not math.isfinite(pressure_pa) or pressure_pa <= 0.0:
        raise AirPermUnitError("INVALID_PRESSURE_PA", f"Pressure Pa must be positive finite, got {pressure_pa}")
    base_lm2s = Decimal(str(cfm_value)) * CFM_TO_LM2S_DECIMAL
    pressure_factor = Decimal(str(math.sqrt(DEFAULT_PRESSURE_PA / pressure_pa)))
    converted = (base_lm2s * pressure_factor).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    return float(converted)


def l_m2_s_to_cfm(lm2s_value: float, pressure_pa: float = DEFAULT_PRESSURE_PA) -> float:
    """Convert L/(m^2*s) permeability to CFM normalized to 125 Pa."""
    if not math.isfinite(lm2s_value) or lm2s_value <= 0.0:
        raise AirPermUnitError("NON_POSITIVE_PERMEABILITY", f"L/m2/s value must be positive finite, got {lm2s_value}")
    if not math.isfinite(pressure_pa) or pressure_pa <= 0.0:
        raise AirPermUnitError("INVALID_PRESSURE_PA", f"Pressure Pa must be positive finite, got {pressure_pa}")
    pressure_factor = Decimal(str(math.sqrt(DEFAULT_PRESSURE_PA / pressure_pa)))
    converted = ((Decimal(str(lm2s_value)) * pressure_factor) / CFM_TO_LM2S_DECIMAL).quantize(
        Decimal("0.0001"), rounding=ROUND_HALF_UP
    )
    return float(converted)


def mesh_to_micron(mesh_count: float) -> float:
    """Convert industrial sieve mesh count to nominal micron aperture via log-linear interpolation."""
    if not math.isfinite(mesh_count) or mesh_count < 10.0 or mesh_count > 2500.0:
        raise AirPermUnitError("MESH_OUT_OF_RANGE", f"Mesh count {mesh_count} outside [10, 2500]")
    if mesh_count <= MESH_MICRON_ANCHORS[0][0]:
        return MESH_MICRON_ANCHORS[0][1] * (MESH_MICRON_ANCHORS[0][0] / mesh_count)
    if mesh_count >= MESH_MICRON_ANCHORS[-1][0]:
        return MESH_MICRON_ANCHORS[-1][1] * (MESH_MICRON_ANCHORS[-1][0] / mesh_count)
    for idx in range(len(MESH_MICRON_ANCHORS) - 1):
        m0, u0 = MESH_MICRON_ANCHORS[idx]
        m1, u1 = MESH_MICRON_ANCHORS[idx + 1]
        if m0 <= mesh_count <= m1:
            t = (math.log(mesh_count) - math.log(m0)) / (math.log(m1) - math.log(m0))
            return math.exp(math.log(u0) + t * (math.log(u1) - math.log(u0)))
    raise AirPermUnitError("MESH_OUT_OF_RANGE", f"Unable to interpolate mesh {mesh_count}")


def micron_to_mesh(micron_um: float) -> float:
    """Convert nominal micron pore size back to industrial mesh count."""
    if not math.isfinite(micron_um) or micron_um < 2.0 or micron_um > 2000.0:
        raise AirPermUnitError("MICRON_OUT_OF_RANGE", f"Micron value {micron_um} outside [2, 2000]")
    if micron_um >= MESH_MICRON_ANCHORS[0][1]:
        return MESH_MICRON_ANCHORS[0][0] * (MESH_MICRON_ANCHORS[0][1] / micron_um)
    if micron_um <= MESH_MICRON_ANCHORS[-1][1]:
        return MESH_MICRON_ANCHORS[-1][0] * (MESH_MICRON_ANCHORS[-1][1] / micron_um)
    for idx in range(len(MESH_MICRON_ANCHORS) - 1):
        m0, u0 = MESH_MICRON_ANCHORS[idx]
        m1, u1 = MESH_MICRON_ANCHORS[idx + 1]
        if u1 <= micron_um <= u0:
            t = (math.log(micron_um) - math.log(u0)) / (math.log(u1) - math.log(u0))
            return math.exp(math.log(m0) + t * (math.log(m1) - math.log(m0)))
    raise AirPermUnitError("MICRON_OUT_OF_RANGE", f"Unable to interpolate micron {micron_um}")


def _classify_flow_band(l_m2_s: float) -> FlowBand:
    if l_m2_s < 35.0:
        return FlowBand.ULTRA_TIGHT
    if l_m2_s < 110.0:
        return FlowBand.TIGHT_CAKE
    if l_m2_s < 260.0:
        return FlowBand.STANDARD_DEWATER
    return FlowBand.HIGH_FLUX


class AirPermUnitNormService:
    """Normalizes permeability units, pore apertures, and weave taxonomy from parsed tokens."""

    def normalize_permeability(
        self,
        value: float,
        unit: str,
        pressure_pa: float = DEFAULT_PRESSURE_PA,
    ) -> PermeabilityMeasure:
        clean_unit = unit.strip().upper().replace("^2", "2")
        if not math.isfinite(value) or value <= 0.0:
            raise AirPermUnitError("NON_POSITIVE_PERMEABILITY", f"Invalid permeability {value}")
        if not math.isfinite(pressure_pa) or pressure_pa <= 0.0:
            raise AirPermUnitError("INVALID_PRESSURE_PA", f"Invalid pressure {pressure_pa}")

        if clean_unit == "CFM":
            lm2s = cfm_to_l_m2_s(value, pressure_pa=pressure_pa)
            cfm = float(
                (Decimal(str(value)) * Decimal(str(math.sqrt(DEFAULT_PRESSURE_PA / pressure_pa)))).quantize(
                    Decimal("0.0001"), rounding=ROUND_HALF_UP
                )
            )
        elif clean_unit in {"L/M2/S", "LM2S"}:
            pressure_factor = math.sqrt(DEFAULT_PRESSURE_PA / pressure_pa)
            lm2s = round(value * pressure_factor, 4)
            cfm = l_m2_s_to_cfm(value, pressure_pa=pressure_pa)
        elif clean_unit in {"M3/M2/MIN", "CMM"}:
            lm2s_raw = float(Decimal(str(value)) * M3_M2_MIN_TO_LM2S)
            pressure_factor = math.sqrt(DEFAULT_PRESSURE_PA / pressure_pa)
            lm2s = round(lm2s_raw * pressure_factor, 4)
            cfm = l_m2_s_to_cfm(lm2s_raw, pressure_pa=pressure_pa)
        else:
            raise AirPermUnitError("UNSUPPORTED_AIRPERM_UNIT", f"Unsupported unit {unit}")

        return PermeabilityMeasure(
            raw_value=value,
            raw_unit=unit,
            l_m2_s=lm2s,
            cfm_ft2_min=cfm,
            pressure_pa=DEFAULT_PRESSURE_PA,
            flow_band=_classify_flow_band(lm2s),
        )

    def normalize_aperture(self, value: float, unit: str) -> ApertureMeasure:
        clean_unit = unit.strip().lower()
        if clean_unit in {"目", "mesh"}:
            micron = mesh_to_micron(value)
            return ApertureMeasure(
                raw_value=value,
                raw_unit=unit,
                micron_um=micron,
                mesh_count=value,
                precision_note="LOG_LINEAR_MESH_TO_MICRON",
            )
        if clean_unit in {"μm", "um", "微米"}:
            mesh = micron_to_mesh(value)
            return ApertureMeasure(
                raw_value=value,
                raw_unit=unit,
                micron_um=value,
                mesh_count=mesh,
                precision_note="LOG_LINEAR_MICRON_TO_MESH",
            )
        raise AirPermUnitError("UNSUPPORTED_APERTURE_UNIT", f"Unsupported aperture unit {unit}")

    def classify_weave(
        self,
        terms: list[str],
        grade_code: str | None = None,
    ) -> WeaveClassification:
        joined = " ".join(terms).upper()
        matched: list[str] = []
        weave_type = WeaveType.UNKNOWN
        yarn_form = YarnForm.UNKNOWN

        for alias, wtype in (
            ("斜纹", WeaveType.TWILL),
            ("TWILL", WeaveType.TWILL),
            ("缎纹", WeaveType.SATIN),
            ("SATIN", WeaveType.SATIN),
            ("平纹", WeaveType.PLAIN),
            ("PLAIN", WeaveType.PLAIN),
            ("双层", WeaveType.DOUBLE_LAYER),
            ("DOUBLE", WeaveType.DOUBLE_LAYER),
        ):
            if alias in joined:
                weave_type = wtype
                matched.append(alias)
                break

        for alias, yform in (
            ("单丝", YarnForm.MONOFILAMENT),
            ("MONO", YarnForm.MONOFILAMENT),
            ("复丝", YarnForm.MULTIFILAMENT),
            ("长丝", YarnForm.MULTIFILAMENT),
            ("MULTI", YarnForm.MULTIFILAMENT),
            ("短纤", YarnForm.STAPLE),
            ("STAPLE", YarnForm.STAPLE),
        ):
            if alias in joined:
                yarn_form = yform
                matched.append(alias)
                break

        if grade_code and grade_code in GRADE_DEFAULT_POLYMER:
            _, def_weave, def_yarn = GRADE_DEFAULT_POLYMER[grade_code]
            if weave_type == WeaveType.UNKNOWN:
                weave_type = def_weave
            if yarn_form == YarnForm.UNKNOWN:
                yarn_form = def_yarn

        release_base = {
            WeaveType.SATIN: 0.90,
            WeaveType.TWILL: 0.78,
            WeaveType.PLAIN: 0.60,
            WeaveType.DOUBLE_LAYER: 0.82,
            WeaveType.UNKNOWN: 0.65,
        }[weave_type]
        if yarn_form == YarnForm.MONOFILAMENT:
            release_score = min(0.98, release_base + 0.08)
            blinding_risk = "LOW"
        elif yarn_form == YarnForm.STAPLE:
            release_score = max(0.35, release_base - 0.14)
            blinding_risk = "HIGH"
        else:
            release_score = release_base
            blinding_risk = "MODERATE"

        return WeaveClassification(
            weave_type=weave_type,
            yarn_form=yarn_form,
            cake_release_score=release_score,
            blinding_risk=blinding_risk,
            matched_aliases=tuple(matched),
        )

    def normalize_tokens(
        self,
        tokens: tuple[ParsedClothToken, ...] | list[ParsedClothToken],
        pressure_pa: float = DEFAULT_PRESSURE_PA,
    ) -> NormalizedClothSpec:
        polymer = "UNKNOWN"
        grade_code: str | None = None
        perm: PermeabilityMeasure | None = None
        aperture: ApertureMeasure | None = None
        temp_c: float | None = None
        ph_val: float | None = None
        warnings: list[str] = []
        raw_terms = [tok.normalized for tok in tokens]

        for tok in tokens:
            if tok.kind == TokenKind.CLOTH_GRADE and grade_code is None:
                grade_code = tok.normalized.upper()
            elif tok.kind == TokenKind.POLYMER_CODE and polymer == "UNKNOWN":
                polymer = POLYMER_ALIAS_MAP.get(tok.normalized.upper(), POLYMER_ALIAS_MAP.get(tok.normalized, "UNKNOWN"))
            elif tok.kind == TokenKind.AIRPERM_SPEC and perm is None:
                m = re.match(r"^(\d+(?:\.\d+)?)(CFM|L/M2/S|L/M\^2/S|M3/M2/MIN)$", tok.normalized, re.I)
                if m:
                    perm = self.normalize_permeability(float(m.group(1)), m.group(2), pressure_pa=pressure_pa)
            elif tok.kind in {TokenKind.MESH_SPEC, TokenKind.MICRON_SPEC} and aperture is None:
                m = re.match(r"^(\d+(?:\.\d+)?)(目|μm|um|微米)$", tok.normalized, re.I)
                if m:
                    aperture = self.normalize_aperture(float(m.group(1)), m.group(2))
            elif tok.kind == TokenKind.TEMP_SPEC and temp_c is None:
                m = re.match(r"^(-?\d+(?:\.\d+)?)(?:℃|°C|C)$", tok.normalized, re.I)
                if m:
                    temp_c = float(m.group(1))
            elif tok.kind == TokenKind.PH_SPEC and ph_val is None:
                m = re.match(r"^PH(\d+(?:\.\d+)?)$", tok.normalized, re.I)
                if m:
                    ph_val = float(m.group(1))

        if polymer == "UNKNOWN" and grade_code and grade_code in GRADE_DEFAULT_POLYMER:
            polymer = GRADE_DEFAULT_POLYMER[grade_code][0]
            warnings.append(f"POLYMER_INFERRED_FROM_GRADE:{grade_code}")

        weave = self.classify_weave(raw_terms, grade_code=grade_code)
        return NormalizedClothSpec(
            polymer_family=polymer,
            grade_code=grade_code,
            permeability=perm,
            aperture=aperture,
            weave=weave,
            temperature_c=temp_c,
            ph_value=ph_val,
            warnings=tuple(warnings),
        )
