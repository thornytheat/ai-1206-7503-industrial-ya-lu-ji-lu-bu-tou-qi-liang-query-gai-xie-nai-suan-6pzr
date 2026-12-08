"""Numerically stable shifted LogSumExp/Softmax, temperature scaling, and Helmholtz OOD guard."""

from __future__ import annotations

import math
from decimal import Decimal, localcontext

from .contracts import CalibratedCandidate, CalibrationConfig, CalibrationSummary


def shifted_logsumexp(values: list[float] | tuple[float, ...]) -> float:
    """Compute log(sum(exp(x_i))) without overflow/underflow using max-value shift."""
    if not values:
        raise ValueError("shifted_logsumexp requires at least one logit")
    for val in values:
        if not math.isfinite(val):
            raise ValueError(f"Non-finite logit encountered: {val}")
    max_v = max(values)
    sum_exp = sum(math.exp(v - max_v) for v in values)
    return max_v + math.log(sum_exp)


def shifted_softmax(
    logits: list[float] | tuple[float, ...],
    temperature: float = 1.0,
) -> tuple[float, ...]:
    """Compute temperature-scaled Softmax probabilities immune to ±500 overflow/underflow."""
    if not logits:
        return ()
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"Temperature must be positive finite, got {temperature}")
    scaled = [x / temperature for x in logits]
    lse = shifted_logsumexp(scaled)
    return tuple(math.exp(z - lse) for z in scaled)


def helmholtz_free_energy(
    logits: list[float] | tuple[float, ...],
    temperature: float = 1.0,
) -> float:
    """Compute Helmholtz free energy F(x; T) = -T * logsumexp(x / T); higher means more OOD."""
    if not logits:
        return float("inf")
    if temperature <= 0.0:
        raise ValueError(f"Temperature must be positive, got {temperature}")
    scaled = [x / temperature for x in logits]
    return -temperature * shifted_logsumexp(scaled)


def verify_against_decimal_oracle(
    logits: list[float] | tuple[float, ...],
    temperature: float = 1.0,
    precision: int = 60,
) -> tuple[float, float]:
    """Compare float shifted Softmax and LogSumExp against 60-digit Decimal oracle."""
    if not logits:
        return 0.0, 0.0
    float_probs = shifted_softmax(logits, temperature=temperature)
    float_lse = shifted_logsumexp([x / temperature for x in logits])

    with localcontext() as ctx:
        ctx.prec = precision
        t_dec = Decimal(str(temperature))
        scaled = [Decimal(str(x)) / t_dec for x in logits]
        max_z = max(scaled)
        exp_shifted = [(z - max_z).exp() for z in scaled]
        sum_exp = sum(exp_shifted)
        oracle_lse = max_z + sum_exp.ln()
        oracle_probs = [float(e / sum_exp) for e in exp_shifted]
        lse_err = abs(float_lse - float(oracle_lse))
        max_prob_err = max(abs(a - b) for a, b in zip(float_probs, oracle_probs))
    return max_prob_err, lse_err


def compute_ece(
    prob_vectors: list[tuple[float, ...] | list[float]],
    true_indices: list[int],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error across top-predicted confidence bins."""
    if not prob_vectors or len(prob_vectors) != len(true_indices):
        return 0.0
    total = len(prob_vectors)
    ece = 0.0
    for bin_idx in range(n_bins):
        low = bin_idx / n_bins
        high = (bin_idx + 1) / n_bins
        members: list[tuple[float, int]] = []
        for probs, y in zip(prob_vectors, true_indices):
            pred_idx = max(range(len(probs)), key=lambda i: probs[i])
            conf = probs[pred_idx]
            in_bin = (low <= conf <= high) if bin_idx == n_bins - 1 else (low <= conf < high)
            if in_bin:
                members.append((conf, 1 if pred_idx == y else 0))
        if not members:
            continue
        avg_conf = sum(c for c, _ in members) / len(members)
        avg_acc = sum(acc for _, acc in members) / len(members)
        ece += (len(members) / total) * abs(avg_acc - avg_conf)
    return round(ece, 8)


class FilterProbCalService:
    """Performs temperature-scaled logit calibration and Helmholtz free-energy OOD rejection."""

    def __init__(self, config: CalibrationConfig | None = None) -> None:
        self.config = config or CalibrationConfig()

    def fit_temperature(
        self,
        val_logits: list[list[float] | tuple[float, ...]],
        true_indices: list[int],
        t_min: float = 0.25,
        t_max: float = 5.0,
    ) -> tuple[float, float, float]:
        """Optimize calibration temperature T via coarse grid + golden-section NLL minimization."""
        if not val_logits or len(val_logits) != len(true_indices):
            return self.config.temperature, 0.0, 0.0

        def nll(temp: float) -> float:
            loss = 0.0
            for logits, target in zip(val_logits, true_indices):
                probs = shifted_softmax(logits, temperature=temp)
                p = max(1e-15, probs[target])
                loss -= math.log(p)
            return loss / len(val_logits)

        raw_probs = [shifted_softmax(row, temperature=1.0) for row in val_logits]
        ece_before = compute_ece(raw_probs, true_indices)

        steps = 48
        best_t = 1.0
        best_nll = float("inf")
        for idx in range(steps + 1):
            t_val = t_min + (t_max - t_min) * idx / steps
            val = nll(t_val)
            if val < best_nll:
                best_nll = val
                best_t = t_val

        # Golden-section refinement around best grid point
        span = (t_max - t_min) / steps
        left = max(t_min, best_t - span)
        right = min(t_max, best_t + span)
        phi = (math.sqrt(5.0) - 1.0) / 2.0
        for _ in range(28):
            x1 = right - phi * (right - left)
            x2 = left + phi * (right - left)
            if nll(x1) < nll(x2):
                right = x2
            else:
                left = x1
        opt_t = round((left + right) * 0.5, 6)

        cal_probs = [shifted_softmax(row, temperature=opt_t) for row in val_logits]
        ece_after = compute_ece(cal_probs, true_indices)
        self.config = CalibrationConfig(
            temperature=opt_t,
            energy_threshold=self.config.energy_threshold,
            min_confidence=self.config.min_confidence,
            max_logit_clamp=self.config.max_logit_clamp,
        )
        return opt_t, ece_before, ece_after

    def calibrate_candidates(
        self,
        candidate_ids: list[str] | tuple[str, ...],
        logits: list[float] | tuple[float, ...],
        temperature: float | None = None,
    ) -> CalibrationSummary:
        if len(candidate_ids) != len(logits):
            raise ValueError("candidate_ids and logits must have equal length")
        if not logits:
            return CalibrationSummary(
                temperature=temperature or self.config.temperature,
                log_partition=0.0,
                free_energy=float("inf"),
                ood_rejected=True,
                ood_reason="EMPTY_CANDIDATE_LOGITS",
                candidates=(),
                max_decimal_error=0.0,
            )

        temp = temperature if temperature is not None else self.config.temperature
        probs = shifted_softmax(logits, temperature=temp)
        log_part = shifted_logsumexp([x / temp for x in logits])
        energy = -temp * log_part
        max_prob_err, lse_err = verify_against_decimal_oracle(logits, temperature=temp)
        max_prob = max(probs)

        ood_energy = energy > self.config.energy_threshold
        ood_conf = max_prob < self.config.min_confidence
        ood_rejected = ood_energy or ood_conf
        if ood_energy and ood_conf:
            ood_reason = "OOD_ENERGY_AND_LOW_CONFIDENCE"
        elif ood_energy:
            ood_reason = "OOD_ENERGY_REJECT"
        elif ood_conf:
            ood_reason = "LOW_CALIBRATED_CONFIDENCE_REJECT"
        else:
            ood_reason = "IN_DISTRIBUTION_ACCEPTED"

        items: list[CalibratedCandidate] = []
        for cid, raw_l, prob in zip(candidate_ids, logits, probs):
            decision = "REJECT_OOD" if ood_rejected else ("ACCEPT" if prob >= self.config.min_confidence else "SECONDARY")
            items.append(
                CalibratedCandidate(
                    candidate_id=cid,
                    raw_logit=raw_l,
                    calibrated_prob=prob,
                    free_energy=energy,
                    is_ood=ood_rejected,
                    decision=decision,
                )
            )

        items.sort(key=lambda item: item.calibrated_prob, reverse=True)
        return CalibrationSummary(
            temperature=temp,
            log_partition=log_part,
            free_energy=energy,
            ood_rejected=ood_rejected,
            ood_reason=ood_reason,
            candidates=tuple(items),
            max_decimal_error=max(max_prob_err, lse_err),
        )
