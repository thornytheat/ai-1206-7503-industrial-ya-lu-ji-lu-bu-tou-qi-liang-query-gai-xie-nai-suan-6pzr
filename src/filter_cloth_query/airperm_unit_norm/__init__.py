"""Air permeability unit normalization, mesh/micron conversion, and weave classification facade."""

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
from .service import AirPermUnitNormService, cfm_to_l_m2_s, l_m2_s_to_cfm, mesh_to_micron, micron_to_mesh

__all__ = [
    "AirPermUnitError",
    "AirPermUnitNormService",
    "ApertureMeasure",
    "FlowBand",
    "NormalizedClothSpec",
    "PermeabilityMeasure",
    "WeaveClassification",
    "WeaveType",
    "YarnForm",
    "cfm_to_l_m2_s",
    "l_m2_s_to_cfm",
    "mesh_to_micron",
    "micron_to_mesh",
]
