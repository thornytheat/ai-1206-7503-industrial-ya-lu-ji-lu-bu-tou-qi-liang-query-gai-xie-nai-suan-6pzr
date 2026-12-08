"""Unit tests for airperm_unit_norm permeability, mesh/micron conversion, and weave taxonomy."""

from __future__ import annotations

import unittest

from filter_cloth_query.airperm_unit_norm import (
    AirPermUnitError,
    AirPermUnitNormService,
    FlowBand,
    WeaveType,
    YarnForm,
    cfm_to_l_m2_s,
    l_m2_s_to_cfm,
    mesh_to_micron,
    micron_to_mesh,
)
from filter_cloth_query.cloth_query_parser import parse_cloth_query


class TestAirPermUnitNorm(unittest.TestCase):
    """Contract and precision tests for filter cloth physical unit normalization."""

    def test_cfm_and_lm2s_roundtrip_parity(self) -> None:
        lm2s = cfm_to_l_m2_s(20.0)
        self.assertAlmostEqual(lm2s, 101.6, places=4)
        back_cfm = l_m2_s_to_cfm(lm2s)
        self.assertAlmostEqual(back_cfm, 20.0, places=3)

    def test_pressure_correction_scales_by_sqrt_ratio(self) -> None:
        # 500 Pa reading is 2x higher flow than at 125 Pa reference, so ref = obs * sqrt(125/500) = obs * 0.5
        svc = AirPermUnitNormService()
        m_ref = svc.normalize_permeability(100.0, "L/m2/s", pressure_pa=125.0)
        m_high_dp = svc.normalize_permeability(200.0, "L/m2/s", pressure_pa=500.0)
        self.assertAlmostEqual(m_ref.l_m2_s, m_high_dp.l_m2_s, places=3)
        self.assertEqual(m_high_dp.flow_band, FlowBand.TIGHT_CAKE)

    def test_mesh_micron_log_linear_conversion(self) -> None:
        self.assertAlmostEqual(mesh_to_micron(200.0), 75.0, places=2)
        self.assertAlmostEqual(mesh_to_micron(400.0), 38.0, places=2)
        mid_micron = mesh_to_micron(300.0)
        self.assertAlmostEqual(mid_micron, 48.0, places=2)
        back_mesh = micron_to_mesh(mid_micron)
        self.assertAlmostEqual(back_mesh, 300.0, places=1)

    def test_invalid_permeability_and_aperture_rejected(self) -> None:
        with self.assertRaises(AirPermUnitError) as c1:
            cfm_to_l_m2_s(-5.0)
        self.assertEqual(c1.exception.code, "NON_POSITIVE_PERMEABILITY")

        with self.assertRaises(AirPermUnitError) as c2:
            cfm_to_l_m2_s(10.0, pressure_pa=0.0)
        self.assertEqual(c2.exception.code, "INVALID_PRESSURE_PA")

        with self.assertRaises(AirPermUnitError) as c3:
            mesh_to_micron(5000.0)
        self.assertEqual(c3.exception.code, "MESH_OUT_OF_RANGE")

    def test_weave_and_yarn_classification_with_grade_fallback(self) -> None:
        svc = AirPermUnitNormService()
        cls_satin = svc.classify_weave(["压光缎纹", "单丝"])
        self.assertEqual(cls_satin.weave_type, WeaveType.SATIN)
        self.assertEqual(cls_satin.yarn_form, YarnForm.MONOFILAMENT)
        self.assertEqual(cls_satin.blinding_risk, "LOW")

        cls_grade = svc.classify_weave(["750B"], grade_code="750B")
        self.assertEqual(cls_grade.weave_type, WeaveType.TWILL)
        self.assertEqual(cls_grade.yarn_form, YarnForm.MULTIFILAMENT)

    def test_normalize_tokens_end_to_end(self) -> None:
        parsed = parse_cloth_query("750B 250目 18CFM pH2.0 65℃")
        svc = AirPermUnitNormService()
        spec = svc.normalize_tokens(parsed.tokens)
        self.assertEqual(spec.polymer_family, "PP")
        self.assertEqual(spec.grade_code, "750B")
        self.assertIsNotNone(spec.permeability)
        assert spec.permeability is not None
        self.assertAlmostEqual(spec.permeability.l_m2_s, 91.44, places=2)
        self.assertIsNotNone(spec.aperture)
        assert spec.aperture is not None
        self.assertAlmostEqual(spec.aperture.micron_um, 61.0, places=1)
        self.assertEqual(spec.ph_value, 2.0)
        self.assertEqual(spec.temperature_c, 65.0)


if __name__ == "__main__":
    unittest.main()
