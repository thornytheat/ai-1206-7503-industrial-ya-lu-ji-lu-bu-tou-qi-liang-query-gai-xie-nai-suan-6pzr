"""Unit tests for acid_swell_guard chemical compatibility and UTC half-open [start, end) windows."""

from __future__ import annotations

import unittest

from filter_cloth_query.acid_swell_guard import (
    AcidSwellGuardService,
    GateDecision,
    PolicyWindow,
    WindowOverlapError,
    detect_window_overlaps,
)


class TestAcidSwellGuard(unittest.TestCase):
    """Contract and boundary tests for chemical swelling gating and policy windows."""

    def test_strong_acid_blocks_pa_and_fuming_pet_while_allowing_pp_ptfe(self) -> None:
        guard = AcidSwellGuardService(config_hash="v1")
        res = guard.screen_candidates(
            candidates=[
                {"sku": "PP-750B", "polymer": "PP"},
                {"sku": "PET-621", "polymer": "PET"},
                {"sku": "PA-108", "polymer": "PA"},
                {"sku": "PTFE-901", "polymer": "PTFE"},
            ],
            slurry_ph=0.8,
            slurry_temp_c=60.0,
            eval_time_utc="2026-06-15T08:00:00Z",
        )
        approved_ids = {a.candidate_id for a in res.approved}
        blocked_map = {b.candidate_id: b.reason_codes for b in res.intercepted}
        self.assertEqual(approved_ids, {"PP-750B", "PTFE-901"})
        self.assertIn("PA-108", blocked_map)
        self.assertIn("ACID_HYDROLYSIS_SWELL_BLOCK", blocked_map["PA-108"])
        self.assertIn("PET-621", blocked_map)
        self.assertIn("PET_STRONG_ACID_SWELL_BLOCK", blocked_map["PET-621"])

    def test_hot_alkali_blocks_pet_hydrolysis(self) -> None:
        guard = AcidSwellGuardService(config_hash="v1")
        assess, _ = guard.evaluate_candidate(
            candidate_id="PET-621",
            polymer_family="PET",
            slurry_ph=10.2,
            slurry_temp_c=72.0,
            eval_time_utc="2026-06-15T08:00:00Z",
        )
        self.assertEqual(assess.decision, GateDecision.BLOCK)
        self.assertIn("PET_HOT_ALKALI_HYDROLYSIS_BLOCK", assess.reason_codes)

    def test_half_open_utc_window_boundary_exact_handoff(self) -> None:
        q2 = PolicyWindow(
            policy_id="POL-PA-Q2",
            version=1,
            polymer_family="PA",
            ph_min=0.0,
            ph_max=5.0,
            max_temp_c=100.0,
            start_utc="2026-04-01T00:00:00Z",
            end_utc="2026-07-01T00:00:00Z",
            action="BLOCK",
        )
        q3 = PolicyWindow(
            policy_id="POL-PA-Q3",
            version=2,
            polymer_family="PA",
            ph_min=0.0,
            ph_max=5.0,
            max_temp_c=100.0,
            start_utc="2026-07-01T00:00:00Z",
            end_utc="2026-10-01T00:00:00Z",
            action="BLOCK",
        )
        self.assertEqual(detect_window_overlaps([q2, q3]), ())
        guard = AcidSwellGuardService(windows=[q2, q3], strict_overlap=True)
        # Exactly at boundary 2026-07-01T00:00:00Z (+08:00 equivalent 2026-07-01T08:00:00+08:00)
        at_boundary, _ = guard.evaluate_candidate("PA-108", "PA", 4.0, 40.0, "2026-07-01T08:00:00+08:00")
        self.assertEqual(at_boundary.active_policy_ids, ("POL-PA-Q3",))

        before_boundary, _ = guard.evaluate_candidate("PA-108", "PA", 4.0, 40.0, "2026-06-30T23:59:59Z")
        self.assertEqual(before_boundary.active_policy_ids, ("POL-PA-Q2",))

    def test_overlapping_policy_windows_detected_and_rejected_in_strict_mode(self) -> None:
        w1 = PolicyWindow("P1", 1, "PET", 0.0, 2.0, 110.0, "2026-05-01T00:00:00Z", "2026-08-01T00:00:00Z")
        w2 = PolicyWindow("P2", 2, "PET", 0.0, 1.5, 100.0, "2026-07-15T00:00:00Z", "2026-09-01T00:00:00Z")
        conflicts = detect_window_overlaps([w1, w2])
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0].overlap_start_utc, "2026-07-15T00:00:00Z")
        self.assertEqual(conflicts[0].overlap_end_utc, "2026-08-01T00:00:00Z")
        with self.assertRaises(WindowOverlapError):
            AcidSwellGuardService(windows=[w1, w2], strict_overlap=True)

    def test_oxidizing_agent_and_thermal_creep_block_pp(self) -> None:
        guard = AcidSwellGuardService()
        assess, _ = guard.evaluate_candidate(
            candidate_id="PP-750B",
            polymer_family="PP",
            slurry_ph=1.5,
            slurry_temp_c=112.0,
            eval_time_utc="2026-06-15T08:00:00Z",
            chemical_agents=["HNO3"],
        )
        self.assertEqual(assess.decision, GateDecision.BLOCK)
        self.assertIn("THERMAL_CREEP_SWELL_BLOCK", assess.reason_codes)
        self.assertIn("AGENT_INCOMPATIBLE_BLOCK:HNO3", assess.reason_codes)

    def test_config_hash_cache_invalidation_clears_stale_verdict(self) -> None:
        guard = AcidSwellGuardService(config_hash="cfg-1")
        _, hit1 = guard.evaluate_candidate("PP-750B", "PP", 2.0, 50.0, "2026-06-15T08:00:00Z")
        _, hit2 = guard.evaluate_candidate("PP-750B", "PP", 2.0, 50.0, "2026-06-15T08:00:00Z")
        self.assertFalse(hit1)
        self.assertTrue(hit2)
        guard.invalidate_cache(new_config_hash="cfg-2")
        _, hit3 = guard.evaluate_candidate("PP-750B", "PP", 2.0, 50.0, "2026-06-15T08:00:00Z")
        self.assertFalse(hit3)


if __name__ == "__main__":
    unittest.main()
