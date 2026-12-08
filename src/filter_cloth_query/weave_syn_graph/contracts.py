"""Contracts for synonym graph condensation, cycle reports, and constrained beam-search rewrites."""

from __future__ import annotations

from dataclasses import dataclass, field


class CyclicRewriteGraphError(ValueError):
    """Raised when strict acyclic validation encounters synonym cycles or self-loops."""

    def __init__(self, cycle_sccs: tuple[tuple[str, ...], ...]) -> None:
        self.cycle_sccs = cycle_sccs
        summary = "; ".join(" <-> ".join(comp) for comp in cycle_sccs)
        super().__init__(f"[SYNONYM_GRAPH_CYCLE] Detected cyclic equivalence components: {summary}")


@dataclass(frozen=True)
class SynEdge:
    """Directed weighted synonym/specification expansion edge in the cloth lexicon."""

    src: str
    dst: str
    weight: float
    relation: str = "ALIAS"
    polymer_tag: str = "ANY"
    min_perm_l_m2_s: float = 0.0
    max_perm_l_m2_s: float = 10000.0

    def to_dict(self) -> dict[str, object]:
        return {
            "src": self.src,
            "dst": self.dst,
            "weight": self.weight,
            "relation": self.relation,
            "polymer_tag": self.polymer_tag,
            "min_perm_l_m2_s": self.min_perm_l_m2_s,
            "max_perm_l_m2_s": self.max_perm_l_m2_s,
        }


@dataclass(frozen=True)
class CycleReport:
    """Tarjan SCC decomposition report and removed back-edges."""

    has_cycles: bool
    sccs: tuple[tuple[str, ...], ...]
    self_loops: tuple[str, ...]
    removed_edges: tuple[tuple[str, str], ...]
    condensed_edge_count: int

    def to_dict(self) -> dict[str, object]:
        return {
            "has_cycles": self.has_cycles,
            "sccs": [list(comp) for comp in self.sccs],
            "self_loops": list(self.self_loops),
            "removed_edges": [[s, d] for s, d in self.removed_edges],
            "condensed_edge_count": self.condensed_edge_count,
        }


@dataclass(frozen=True)
class RewriteHypothesis:
    """Single beam-search query rewrite path with length-normalized log-probability."""

    tokens: tuple[str, ...]
    raw_score: float
    normalized_score: float
    path_edges: tuple[str, ...]
    blocked_repeats: int = 0
    polymer_hints: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "tokens": list(self.tokens),
            "raw_score": round(self.raw_score, 6),
            "normalized_score": round(self.normalized_score, 6),
            "path_edges": list(self.path_edges),
            "blocked_repeats": self.blocked_repeats,
            "polymer_hints": list(self.polymer_hints),
        }


@dataclass(frozen=True)
class RewritePlan:
    """Complete rewrite plan output with Tarjan cycle audit and cache telemetry."""

    seed_tokens: tuple[str, ...]
    config_hash: str
    cycle_report: CycleReport
    hypotheses: tuple[RewriteHypothesis, ...]
    cache_hit: bool = False
    metadata: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "seed_tokens": list(self.seed_tokens),
            "config_hash": self.config_hash,
            "cycle_report": self.cycle_report.to_dict(),
            "hypotheses": [hyp.to_dict() for hyp in self.hypotheses],
            "cache_hit": self.cache_hit,
        }
