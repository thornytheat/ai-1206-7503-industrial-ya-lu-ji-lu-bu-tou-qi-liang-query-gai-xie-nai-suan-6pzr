"""Tarjan SCC cycle elimination and constrained beam-search rewrite planner with config-hash caching."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict

from .contracts import (
    CycleReport,
    CyclicRewriteGraphError,
    RewriteHypothesis,
    RewritePlan,
    SynEdge,
)


def _canonical_node_key(node: str) -> tuple[int, str]:
    """Deterministic ordering favoring ASCII canonical codes and shorter identifiers."""
    is_ascii = 0 if node.isascii() else 1
    return (is_ascii, f"{len(node):04d}:{node}")


class WeaveSynGraphService:
    """Builds an acyclic cloth synonym DAG and runs n-gram-blocked, length-normalized beam search."""

    def __init__(
        self,
        edges: list[SynEdge] | tuple[SynEdge, ...] = (),
        config_hash: str = "init",
        beam_width: int = 4,
        max_steps: int = 4,
        length_penalty_alpha: float = 0.65,
        no_repeat_ngram_size: int = 2,
        strict_acyclic: bool = False,
    ) -> None:
        self.beam_width = max(1, beam_width)
        self.max_steps = max(1, max_steps)
        self.length_penalty_alpha = max(0.0, min(1.0, length_penalty_alpha))
        self.no_repeat_ngram_size = max(1, no_repeat_ngram_size)
        self.strict_acyclic = strict_acyclic
        self._cache: dict[tuple[tuple[str, ...], float | None, str], RewritePlan] = {}
        self._raw_edges: tuple[SynEdge, ...] = ()
        self._adj: dict[str, list[SynEdge]] = defaultdict(list)
        self._cycle_report = CycleReport(False, (), (), (), 0)
        self._config_hash = config_hash
        self.load_graph(edges, config_hash=config_hash, strict_acyclic=strict_acyclic)

    @property
    def config_hash(self) -> str:
        return self._config_hash

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    def invalidate_cache(self, new_config_hash: str | None = None) -> int:
        """Invalidate all cached rewrite plans upon dictionary rollout or parameter change."""
        cleared = len(self._cache)
        self._cache.clear()
        if new_config_hash is not None:
            self._config_hash = new_config_hash
        return cleared

    def compute_graph_digest(self, edges: list[SynEdge] | tuple[SynEdge, ...]) -> str:
        payload = [
            {
                "src": e.src,
                "dst": e.dst,
                "weight": round(e.weight, 6),
                "relation": e.relation,
                "polymer_tag": e.polymer_tag,
                "min_perm": round(e.min_perm_l_m2_s, 3),
                "max_perm": round(e.max_perm_l_m2_s, 3),
            }
            for e in sorted(edges, key=lambda x: (x.src, x.dst, x.relation))
        ]
        blob = json.dumps(
            {
                "edges": payload,
                "beam_width": self.beam_width,
                "max_steps": self.max_steps,
                "alpha": self.length_penalty_alpha,
                "ngram": self.no_repeat_ngram_size,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    def load_graph(
        self,
        edges: list[SynEdge] | tuple[SynEdge, ...],
        config_hash: str | None = None,
        strict_acyclic: bool | None = None,
    ) -> CycleReport:
        if strict_acyclic is not None:
            self.strict_acyclic = strict_acyclic
        self._raw_edges = tuple(edges)
        effective_hash = config_hash or self.compute_graph_digest(edges)
        self.invalidate_cache(new_config_hash=effective_hash)

        nodes: set[str] = set()
        raw_adj: dict[str, list[SynEdge]] = defaultdict(list)
        self_loops: list[str] = []
        for edge in edges:
            nodes.add(edge.src)
            nodes.add(edge.dst)
            if edge.src == edge.dst:
                self_loops.append(edge.src)
            else:
                raw_adj[edge.src].append(edge)

        sccs = self._tarjan_scc(sorted(nodes), raw_adj)
        cyclic_sccs = tuple(tuple(sorted(comp)) for comp in sccs if len(comp) > 1)
        unique_self_loops = tuple(sorted(set(self_loops)))

        if self.strict_acyclic and (cyclic_sccs or unique_self_loops):
            raise CyclicRewriteGraphError(
                cyclic_sccs + tuple((loop,) for loop in unique_self_loops)
            )

        node_rank: dict[str, tuple[int, str]] = {n: _canonical_node_key(n) for n in nodes}
        scc_index: dict[str, int] = {}
        for cid, comp in enumerate(sccs):
            for node in comp:
                scc_index[node] = cid

        removed_edges: list[tuple[str, str]] = [(s, s) for s in unique_self_loops]
        acyclic_adj: dict[str, list[SynEdge]] = defaultdict(list)
        kept_count = 0

        for edge in edges:
            if edge.src == edge.dst:
                continue
            same_scc = scc_index[edge.src] == scc_index[edge.dst]
            if same_scc:
                # Keep only strictly decreasing canonical rank edges inside a cyclic SCC to break cycles deterministically.
                if node_rank[edge.src] < node_rank[edge.dst]:
                    acyclic_adj[edge.src].append(edge)
                    kept_count += 1
                else:
                    removed_edges.append((edge.src, edge.dst))
            else:
                acyclic_adj[edge.src].append(edge)
                kept_count += 1

        for src in acyclic_adj:
            acyclic_adj[src].sort(key=lambda e: (-e.weight, e.dst))

        self._adj = acyclic_adj
        self._cycle_report = CycleReport(
            has_cycles=bool(cyclic_sccs or unique_self_loops),
            sccs=cyclic_sccs,
            self_loops=unique_self_loops,
            removed_edges=tuple(sorted(set(removed_edges))),
            condensed_edge_count=kept_count,
        )
        return self._cycle_report

    @staticmethod
    def _tarjan_scc(nodes: list[str], adj: dict[str, list[SynEdge]]) -> list[list[str]]:
        index_counter = 0
        indices: dict[str, int] = {}
        lowlink: dict[str, int] = {}
        stack: list[str] = []
        on_stack: set[str] = set()
        components: list[list[str]] = []

        def strongconnect(node: str) -> None:
            nonlocal index_counter
            indices[node] = index_counter
            lowlink[node] = index_counter
            index_counter += 1
            stack.append(node)
            on_stack.add(node)

            for edge in sorted(adj.get(node, ()), key=lambda e: e.dst):
                nxt = edge.dst
                if nxt not in indices:
                    strongconnect(nxt)
                    lowlink[node] = min(lowlink[node], lowlink[nxt])
                elif nxt in on_stack:
                    lowlink[node] = min(lowlink[node], indices[nxt])

            if lowlink[node] == indices[node]:
                comp: list[str] = []
                while True:
                    w = stack.pop()
                    on_stack.remove(w)
                    comp.append(w)
                    if w == node:
                        break
                components.append(comp)

        for node in nodes:
            if node not in indices:
                strongconnect(node)
        return components

    def _length_normalize(self, raw_score: float, seq_len: int) -> float:
        denom = ((5.0 + float(max(1, seq_len))) / 6.0) ** self.length_penalty_alpha
        return raw_score / denom

    def _violates_ngram_block(self, seq: tuple[str, ...], nxt_token: str) -> bool:
        if nxt_token in seq:
            return True
        n = self.no_repeat_ngram_size
        if n <= 1 or len(seq) + 1 < n:
            return False
        candidate_ngram = seq[-(n - 1) :] + (nxt_token,)
        for idx in range(len(seq) - n + 1):
            if seq[idx : idx + n] == candidate_ngram:
                return True
        return False

    def plan_rewrites(
        self,
        seed_tokens: list[str] | tuple[str, ...],
        target_perm_l_m2_s: float | None = None,
    ) -> RewritePlan:
        clean_seeds = tuple(tok for tok in seed_tokens if tok)
        cache_key = (clean_seeds, None if target_perm_l_m2_s is None else round(target_perm_l_m2_s, 3), self._config_hash)
        if cache_key in self._cache:
            cached = self._cache[cache_key]
            return RewritePlan(
                seed_tokens=cached.seed_tokens,
                config_hash=cached.config_hash,
                cycle_report=cached.cycle_report,
                hypotheses=cached.hypotheses,
                cache_hit=True,
                metadata=dict(cached.metadata),
            )

        if not clean_seeds:
            plan = RewritePlan(
                seed_tokens=(),
                config_hash=self._config_hash,
                cycle_report=self._cycle_report,
                hypotheses=(),
                cache_hit=False,
                metadata={"status": "EMPTY_SEED_TOKENS"},
            )
            self._cache[cache_key] = plan
            return plan

        # Beam state: (sequence, raw_score, path_edges, blocked_count, polymer_hints)
        beam: list[tuple[tuple[str, ...], float, tuple[str, ...], int, tuple[str, ...]]] = [
            (clean_seeds, 0.0, (), 0, ())
        ]
        completed: list[RewriteHypothesis] = []

        for _ in range(self.max_steps):
            next_beam: list[tuple[tuple[str, ...], float, tuple[str, ...], int, tuple[str, ...]]] = []
            for seq, raw_score, edges_used, blocked_cnt, poly_hints in beam:
                expanded_any = False
                frontier_nodes = seq[-2:]
                for node in frontier_nodes:
                    for edge in self._adj.get(node, ()):
                        if target_perm_l_m2_s is not None and not (
                            edge.min_perm_l_m2_s <= target_perm_l_m2_s <= edge.max_perm_l_m2_s
                        ):
                            continue
                        if self._violates_ngram_block(seq, edge.dst):
                            blocked_cnt += 1
                            continue
                        expanded_any = True
                        new_seq = seq + (edge.dst,)
                        new_raw = raw_score + edge.weight
                        new_edges = edges_used + (f"{edge.src}->{edge.dst}",)
                        new_poly = (
                            poly_hints + (edge.polymer_tag,)
                            if edge.polymer_tag != "ANY" and edge.polymer_tag not in poly_hints
                            else poly_hints
                        )
                        next_beam.append((new_seq, new_raw, new_edges, blocked_cnt, new_poly))
                if not expanded_any:
                    completed.append(
                        RewriteHypothesis(
                            tokens=seq,
                            raw_score=raw_score,
                            normalized_score=self._length_normalize(raw_score, len(seq)),
                            path_edges=edges_used,
                            blocked_repeats=blocked_cnt,
                            polymer_hints=poly_hints,
                        )
                    )

            if not next_beam:
                break
            next_beam.sort(key=lambda item: self._length_normalize(item[1], len(item[0])), reverse=True)
            beam = next_beam[: self.beam_width]

        for seq, raw_score, edges_used, blocked_cnt, poly_hints in beam:
            completed.append(
                RewriteHypothesis(
                    tokens=seq,
                    raw_score=raw_score,
                    normalized_score=self._length_normalize(raw_score, len(seq)),
                    path_edges=edges_used,
                    blocked_repeats=blocked_cnt,
                    polymer_hints=poly_hints,
                )
            )

        dedup: dict[tuple[str, ...], RewriteHypothesis] = {}
        for hyp in completed:
            prev = dedup.get(hyp.tokens)
            if prev is None or hyp.normalized_score > prev.normalized_score:
                dedup[hyp.tokens] = hyp

        ranked = tuple(
            sorted(dedup.values(), key=lambda h: (h.normalized_score, len(h.tokens)), reverse=True)[: self.beam_width]
        )
        plan = RewritePlan(
            seed_tokens=clean_seeds,
            config_hash=self._config_hash,
            cycle_report=self._cycle_report,
            hypotheses=ranked,
            cache_hit=False,
            metadata={"beam_width": self.beam_width, "alpha": self.length_penalty_alpha},
        )
        self._cache[cache_key] = plan
        return plan
