"""Unit tests for filter_prob_cal shifted Softmax, Decimal parity, ECE reduction, and Helmholtz OOD."""

from __future__ import annotations

import math
import unittest

from filter_cloth_query.filter_prob_cal import (
    CalibrationConfig,
    FilterProbCalService,
    helmholtz_free_energy,
    shifted_logsumexp,
    shifted_softmax,
    verify_against_decimal_oracle,
)


class TestFilterProbCal(unittest.TestCase):
    """Numerical stability, calibration, and OOD rejection tests."""

    def test_extreme_positive_negative_logits_match_decimal_oracle(self) -> None:
        for vec in ([500.0, 498.5, -500.0], [-500.0, -502.0, -505.0], [420.0, 420.0, 419.0]):
            probs = shifted_softmax(vec, temperature=1.0)
            lse = shifted_logsumexp(vec)
            self.assertTrue(all(math.isfinite(p) for p in probs))
            self.assertAlmostEqual(sum(probs), 1.0, places=9)
            self.assertTrue(math.isfinite(lse))
            max_prob_err, lse_err = verify_against_decimal_oracle(vec, temperature=1.0)
            self.assertLess(max_prob_err, 1e-6)
            self.assertLess(lse_err, 1e-6)

    def test_anti_naive_overflow_counterexample(self) -> None:
        extreme = [800.0, 799.0, 798.0]
        with self.assertRaises(OverflowError):
            _ = [math.exp(x) for x in extreme]
        probs = shifted_softmax(extreme)
        self.assertAlmostEqual(sum(probs), 1.0, places=10)
        self.assertGreater(probs[0], probs[1])

    def test_temperature_calibration_reduces_ece_on_overconfident_logits(self) -> None:
        # Deliberately overconfident logits whose raw softmax gives ~0.99 confidence on noisy 70% accuracy
        val_logits = [
            [6.0, 1.0, 0.0],
            [5.8, 1.2, 0.2],
            [0.5, 5.5, 0.3],
            [6.2, 1.1, 0.1],
            [0.4, 0.6, 5.2],
            [5.9, 1.5, 0.3],
            [5.4, 1.8, 0.4],
            [1.0, 5.1, 0.2],
            [5.7, 1.4, 0.1],
            [0.3, 0.5, 5.4],
        ]
        # Indices 3, 6, 8 are misclassified to create overconfidence error at T=1.0
        true_indices = [0, 0, 1, 1, 2, 0, 1, 1, 2, 2]
        svc = FilterProbCalService()
        opt_t, ece_before, ece_after = svc.fit_temperature(val_logits, true_indices)
        self.assertGreater(opt_t, 1.2)
        self.assertLess(ece_after, ece_before)

    def test_helmholtz_free_energy_rejects_ood_flat_and_low_logits(self) -> None:
        svc = FilterProbCalService(
            CalibrationConfig(temperature=1.35, energy_threshold=-1.8, min_confidence=0.36)
        )
        ood_summary = svc.calibrate_candidates(
            ["PP-750B", "PET-621", "PTFE-901"],
            [-4.2, -4.4, -4.3],
        )
        self.assertTrue(ood_summary.ood_rejected)
        self.assertEqual(ood_summary.ood_reason, "OOD_ENERGY_AND_LOW_CONFIDENCE")
        self.assertTrue(all(c.is_ood for c in ood_summary.candidates))

        in_dist = svc.calibrate_candidates(
            ["PP-750B", "PET-621", "PTFE-901"],
            [6.4, 1.2, 0.4],
        )
        self.assertFalse(in_dist.ood_rejected)
        self.assertEqual(in_dist.ood_reason, "IN_DISTRIBUTION_ACCEPTED")
        self.assertLess(in_dist.free_energy, helmholtz_free_energy([-4.2, -4.4, -4.3], 1.35))

    def test_empty_logits_and_length_mismatch_handled_safely(self) -> None:
        svc = FilterProbCalService()
        empty_sum = svc.calibrate_candidates([], [])
        self.assertTrue(empty_sum.ood_rejected)
        self.assertEqual(empty_sum.ood_reason, "EMPTY_CANDIDATE_LOGITS")

        with self.assertRaises(ValueError):
            svc.calibrate_candidates(["A", "B"], [1.0])

    def test_invalid_temperature_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            shifted_softmax([1.0, 2.0], temperature=0.0)
        with self.assertRaises(ValueError):
            helmholtz_free_energy([1.0, 2.0], temperature=-1.0)


if __name__ == "__main__":
    unittest.main()
