"""Chemical swelling guard and UTC half-open [start, end) policy window conflict detector."""

from __future__ import annotations

from datetime import datetime, timezone

from .contracts import (
    GateDecision,
    PolicyWindow,
    RegimeGateResult,
    SwellAssessment,
    WindowOverlapConflict,
    WindowOverlapError,
)

DEFAULT_POLYMER_REGIMES: dict[str, dict[str, object]] = {
    "PP": {
        "ph_min": 0.5,
        "ph_max": 14.0,
        "max_temp_c": 95.0,
        "blocked_agents": frozenset({"HNO3", "OLEUM", "AQUA_REGIA", "王水", "发烟硝酸"}),
    },
    "PET": {
        "ph_min": 1.0,
        "ph_max": 10.5,
        "max_temp_c": 120.0,
        "alkali_temp_cutoff_c": 50.0,
        "blocked_agents": frozenset({"CONC_H2SO4", "NAOH_HOT", "AQUA_REGIA", "发烟浓硫酸", "王水"}),
    },
    "PA": {
        "ph_min": 4.5,
        "ph_max": 13.5,
        "max_temp_c": 105.0,
        "blocked_agents": frozenset({"H2SO4", "HCL", "HNO3", "HF", "AQUA_REGIA", "硫酸", "强酸", "王水"}),
    },
    "PTFE": {
        "ph_min": 0.0,
        "ph_max": 14.0,
        "max_temp_c": 240.0,
        "blocked_agents": frozenset(),
    },
    "PVDF": {
        "ph_min": 0.5,
        "ph_max": 12.0,
        "max_temp_c": 135.0,
        "blocked_agents": frozenset({"NAOH_HOT"}),
    },
}


def parse_utc_timestamp(ts: str) -> datetime:
    """Parse ISO-8601 timestamp string into an aware UTC datetime."""
    normalized = ts.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def detect_window_overlaps(windows: list[PolicyWindow] | tuple[PolicyWindow, ...]) -> tuple[WindowOverlapConflict, ...]:
    """Detect half-open [start, end) overlaps for identical polymer families with intersecting pH bounds."""
    parsed = [
        (w, parse_utc_timestamp(w.start_utc), parse_utc_timestamp(w.end_utc))
        for w in windows
    ]
    conflicts: list[WindowOverlapConflict] = []
    for idx in range(len(parsed)):
        wa, sa, ea = parsed[idx]
        if ea <= sa:
            continue
        for jdx in range(idx + 1, len(parsed)):
            wb, sb, eb = parsed[jdx]
            if eb <= sb:
                continue
            if wa.polymer_family.upper() != wb.polymer_family.upper():
                continue
            ph_overlap = max(wa.ph_min, wb.ph_min) <= min(wa.ph_max, wb.ph_max)
            if not ph_overlap:
                continue
            ov_start = max(sa, sb)
            ov_end = min(ea, eb)
            if ov_start < ov_end:
                conflicts.append(
                    WindowOverlapConflict(
                        window_a=wa.policy_id,
                        window_b=wb.policy_id,
                        polymer_family=wa.polymer_family.upper(),
                        overlap_start_utc=ov_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        overlap_end_utc=ov_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    )
                )
    return tuple(conflicts)


class AcidSwellGuardService:
    """Evaluates chemical swelling mismatches and enforces UTC half-open policy windows."""

    def __init__(
        self,
        windows: list[PolicyWindow] | tuple[PolicyWindow, ...] = (),
        polymer_limits: dict[str, dict[str, object]] | None = None,
        config_hash: str = "init",
        strict_overlap: bool = False,
    ) -> None:
        self._polymer_limits = dict(DEFAULT_POLYMER_REGIMES)
        if polymer_limits:
            for poly, cfg in polymer_limits.items():
                merged = dict(self._polymer_limits.get(poly.upper(), {}))
                merged.update(cfg)
                if "blocked_agents" in merged:
                    merged["blocked_agents"] = frozenset(str(x).upper() for x in merged["blocked_agents"])
                self._polymer_limits[poly.upper()] = merged
        self._windows: tuple[PolicyWindow, ...] = ()
        self._overlap_conflicts: tuple[WindowOverlapConflict, ...] = ()
        self._cache: dict[tuple[object, ...], SwellAssessment] = {}
        self._config_hash = config_hash
        self.load_windows(windows, config_hash=config_hash, strict_overlap=strict_overlap)

    @property
    def config_hash(self) -> str:
        return self._config_hash

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    @property
    def overlap_conflicts(self) -> tuple[WindowOverlapConflict, ...]:
        return self._overlap_conflicts

    def invalidate_cache(self, new_config_hash: str | None = None) -> int:
        cleared = len(self._cache)
        self._cache.clear()
        if new_config_hash is not None:
            self._config_hash = new_config_hash
        return cleared

    def load_windows(
        self,
        windows: list[PolicyWindow] | tuple[PolicyWindow, ...],
        config_hash: str | None = None,
        strict_overlap: bool = False,
    ) -> tuple[WindowOverlapConflict, ...]:
        conflicts = detect_window_overlaps(windows)
        if strict_overlap and conflicts:
            raise WindowOverlapError(conflicts)
        self._windows = tuple(windows)
        self._overlap_conflicts = conflicts
        self.invalidate_cache(new_config_hash=config_hash)
        return conflicts

    def _active_windows_at(self, polymer: str, eval_dt: datetime, ph_val: float) -> list[PolicyWindow]:
        hits: list[PolicyWindow] = []
        poly_up = polymer.upper()
        for win in self._windows:
            if win.polymer_family.upper() != poly_up:
                continue
            start_dt = parse_utc_timestamp(win.start_utc)
            end_dt = parse_utc_timestamp(win.end_utc)
            if start_dt <= eval_dt < end_dt and win.ph_min <= ph_val <= win.ph_max:
                hits.append(win)
        return hits

    def evaluate_candidate(
        self,
        candidate_id: str,
        polymer_family: str,
        slurry_ph: float,
        slurry_temp_c: float,
        eval_time_utc: str,
        chemical_agents: tuple[str, ...] | list[str] = (),
    ) -> tuple[SwellAssessment, bool]:
        eval_dt = parse_utc_timestamp(eval_time_utc)
        norm_utc = eval_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        poly_up = polymer_family.upper()
        agents_key = tuple(sorted(str(a).upper() for a in chemical_agents))
        cache_key = (
            candidate_id,
            poly_up,
            round(slurry_ph, 3),
            round(slurry_temp_c, 2),
            norm_utc,
            agents_key,
            self._config_hash,
        )
        if cache_key in self._cache:
            return self._cache[cache_key], True

        reasons: list[str] = []
        decision = GateDecision.ALLOW
        swelling_index = 0.05

        limits = self._polymer_limits.get(poly_up)
        if limits is None:
            decision = GateDecision.WARN
            reasons.append("UNKNOWN_POLYMER_FAMILY")
            swelling_index = 0.55
        else:
            ph_min = float(limits["ph_min"])
            ph_max = float(limits["ph_max"])
            max_temp = float(limits["max_temp_c"])
            blocked_agents = limits.get("blocked_agents", frozenset())

            if slurry_ph < ph_min:
                gap = ph_min - slurry_ph
                swelling_index = max(swelling_index, min(1.0, 0.72 + gap * 0.12))
                decision = GateDecision.BLOCK
                if poly_up == "PA":
                    reasons.append("ACID_HYDROLYSIS_SWELL_BLOCK")
                elif poly_up == "PET":
                    reasons.append("PET_STRONG_ACID_SWELL_BLOCK")
                else:
                    reasons.append("LOW_PH_CORROSION_BLOCK")

            if slurry_ph > ph_max:
                gap = slurry_ph - ph_max
                swelling_index = max(swelling_index, min(1.0, 0.70 + gap * 0.10))
                decision = GateDecision.BLOCK
                reasons.append("ALKALI_HYDROLYSIS_SWELL_BLOCK")

            alkali_cutoff = limits.get("alkali_temp_cutoff_c")
            if poly_up == "PET" and alkali_cutoff is not None and slurry_ph >= 9.5 and slurry_temp_c >= float(alkali_cutoff):
                swelling_index = max(swelling_index, 0.88)
                decision = GateDecision.BLOCK
                reasons.append("PET_HOT_ALKALI_HYDROLYSIS_BLOCK")

            if slurry_temp_c > max_temp:
                over = slurry_temp_c - max_temp
                swelling_index = max(swelling_index, min(1.0, 0.68 + over * 0.015))
                if over >= 10.0 or poly_up in {"PA", "PET"}:
                    decision = GateDecision.BLOCK
                    reasons.append("THERMAL_CREEP_SWELL_BLOCK")
                else:
                    if decision != GateDecision.BLOCK:
                        decision = GateDecision.WARN
                    reasons.append("THERMAL_MARGIN_WARN")

            for agent in agents_key:
                if agent in blocked_agents or any(b in agent for b in blocked_agents):
                    swelling_index = max(swelling_index, 0.94)
                    decision = GateDecision.BLOCK
                    reasons.append(f"AGENT_INCOMPATIBLE_BLOCK:{agent}")

        active_windows = self._active_windows_at(poly_up, eval_dt, slurry_ph)
        active_ids: list[str] = []
        for win in active_windows:
            active_ids.append(win.policy_id)
            if win.action.upper() == "BLOCK":
                decision = GateDecision.BLOCK
                swelling_index = max(swelling_index, 0.85)
                reasons.append(f"POLICY_WINDOW_BLOCK:{win.policy_id}")
            elif win.action.upper() == "WARN" and decision != GateDecision.BLOCK:
                decision = GateDecision.WARN
                swelling_index = max(swelling_index, 0.45)
                reasons.append(f"POLICY_WINDOW_WARN:{win.policy_id}")

        if not reasons:
            reasons.append("REGIME_COMPATIBLE")

        assessment = SwellAssessment(
            candidate_id=candidate_id,
            polymer_family=poly_up,
            slurry_ph=slurry_ph,
            slurry_temp_c=slurry_temp_c,
            eval_time_utc=norm_utc,
            decision=decision,
            swelling_index=swelling_index,
            reason_codes=tuple(dict.fromkeys(reasons)),
            active_policy_ids=tuple(active_ids),
            config_hash=self._config_hash,
        )
        self._cache[cache_key] = assessment
        return assessment, False

    def screen_candidates(
        self,
        candidates: list[dict[str, object]],
        slurry_ph: float,
        slurry_temp_c: float,
        eval_time_utc: str,
        chemical_agents: tuple[str, ...] | list[str] = (),
    ) -> RegimeGateResult:
        approved: list[SwellAssessment] = []
        intercepted: list[SwellAssessment] = []
        all_cached = bool(candidates)
        for cand in candidates:
            cid = str(cand.get("sku") or cand.get("candidate_id") or "UNKNOWN")
            poly = str(cand.get("polymer") or cand.get("polymer_family") or "UNKNOWN")
            assessment, hit = self.evaluate_candidate(
                candidate_id=cid,
                polymer_family=poly,
                slurry_ph=slurry_ph,
                slurry_temp_c=slurry_temp_c,
                eval_time_utc=eval_time_utc,
                chemical_agents=chemical_agents,
            )
            all_cached = all_cached and hit
            if assessment.decision == GateDecision.BLOCK:
                intercepted.append(assessment)
            else:
                approved.append(assessment)

        return RegimeGateResult(
            approved=tuple(approved),
            intercepted=tuple(intercepted),
            overlap_conflicts=self._overlap_conflicts,
            config_hash=self._config_hash,
            cache_hit=all_cached,
        )
