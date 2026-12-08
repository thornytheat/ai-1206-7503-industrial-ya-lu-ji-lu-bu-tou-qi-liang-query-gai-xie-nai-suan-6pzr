"""Unit tests for weave_syn_graph Tarjan SCC cycle breaking, beam search, and cache invalidation."""

from __future__ import annotations

import unittest

from filter_cloth_query.weave_syn_graph import (
    CyclicRewriteGraphError,
    SynEdge,
    WeaveSynGraphService,
)


class TestWeaveSynGraph(unittest.TestCase):
    """Contract and algorithmic invariant tests for synonym graph rewriting."""

    def test_tarjan_scc_eliminates_cycles_and_self_loops(self) -> None:
        edges = [
            SynEdge("丙纶", "PP", -0.10),
            SynEdge("PP", "聚丙烯", -0.12),
            SynEdge("聚丙烯", "丙纶", -0.14),
            SynEdge("750B", "750B", -0.05),
            SynEdge("750B", "丙纶", -0.15),
            SynEdge("聚丙烯", "PP-TWILL-MULTI", -0.20),
        ]
        svc = WeaveSynGraphService(edges=edges, strict_acyclic=False)
        plan = svc.plan_rewrites(["750B"])
        self.assertTrue(plan.cycle_report.has_cycles)
        self.assertIn("750B", plan.cycle_report.self_loops)
        self.assertTrue(any({"PP", "丙纶", "聚丙烯"}.issubset(set(comp)) for comp in plan.cycle_report.sccs))
        self.assertGreater(len(plan.cycle_report.removed_edges), 0)
        self.assertGreater(len(plan.hypotheses), 0)

    def test_strict_acyclic_mode_raises_on_cycle(self) -> None:
        edges = [
            SynEdge("PP", "丙纶", -0.1),
            SynEdge("丙纶", "PP", -0.1),
        ]
        with self.assertRaises(CyclicRewriteGraphError) as ctx:
            WeaveSynGraphService(edges=edges, strict_acyclic=True)
        self.assertGreater(len(ctx.exception.cycle_sccs), 0)

    def test_ngram_repetition_blocking_prevents_echo_loops(self) -> None:
        edges = [
            SynEdge("750B", "丙纶", -0.1),
            SynEdge("丙纶", "斜纹", -0.1),
            SynEdge("斜纹", "丙纶", -0.05),
            SynEdge("斜纹", "PP-TWILL", -0.2),
        ]
        svc = WeaveSynGraphService(edges=edges, max_steps=4, no_repeat_ngram_size=2, strict_acyclic=False)
        plan = svc.plan_rewrites(["750B"])
        for hyp in plan.hypotheses:
            self.assertEqual(len(hyp.tokens), len(set(hyp.tokens)), f"Repeated token in {hyp.tokens}")

    def test_length_normalization_avoids_degenerate_empty_bias(self) -> None:
        edges = [
            SynEdge("750B", "丙纶斜纹", -0.12),
            SynEdge("丙纶斜纹", "PP-TWILL-MULTI", -0.14),
        ]
        svc_pen = WeaveSynGraphService(edges=edges, length_penalty_alpha=0.8, max_steps=3)
        plan = svc_pen.plan_rewrites(["750B"])
        longer = [h for h in plan.hypotheses if len(h.tokens) >= 2]
        self.assertTrue(longer)
        for hyp in longer:
            # Length normalization divisor > 1 makes negative log score strictly higher (less negative) than raw_score.
            self.assertGreater(hyp.normalized_score, hyp.raw_score)

    def test_permeability_band_edge_filtering(self) -> None:
        edges = [
            SynEdge("滤布", "致密超细", -0.1, min_perm_l_m2_s=10.0, max_perm_l_m2_s=60.0),
            SynEdge("滤布", "高透粗目", -0.1, min_perm_l_m2_s=200.0, max_perm_l_m2_s=600.0),
        ]
        svc = WeaveSynGraphService(edges=edges)
        tight_plan = svc.plan_rewrites(["滤布"], target_perm_l_m2_s=35.0)
        tight_tokens = {tok for h in tight_plan.hypotheses for tok in h.tokens}
        self.assertIn("致密超细", tight_tokens)
        self.assertNotIn("高透粗目", tight_tokens)

    def test_config_hash_cache_hit_and_invalidation(self) -> None:
        edges = [SynEdge("750B", "PP-TWILL-MULTI", -0.15)]
        svc = WeaveSynGraphService(edges=edges, config_hash="hash-v1")
        p1 = svc.plan_rewrites(["750B"])
        self.assertFalse(p1.cache_hit)
        p2 = svc.plan_rewrites(["750B"])
        self.assertTrue(p2.cache_hit)
        self.assertEqual(svc.cache_size, 1)

        cleared = svc.invalidate_cache(new_config_hash="hash-v2")
        self.assertEqual(cleared, 1)
        self.assertEqual(svc.cache_size, 0)
        p3 = svc.plan_rewrites(["750B"])
        self.assertFalse(p3.cache_hit)
        self.assertEqual(p3.config_hash, "hash-v2")


if __name__ == "__main__":
    unittest.main()
