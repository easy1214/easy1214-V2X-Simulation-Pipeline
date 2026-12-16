import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from experimental_map_validation import PASSED, PROBLEM, UNTESTED, WARNING, edge_id
from experimental_spawn_selection import assess_navigation, assess_network, choose_spawn


class SpawnSelectionTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b, self.c, self.d, self.e, self.f = (f"{i}:0:-1" for i in range(6))
        self.lanes = {
            key: {"start_s": 0.0, "end_s": length, "spawn_candidate": True,
                  "geometry_status": UNTESTED}
            for key, length in zip((self.a, self.b, self.c, self.d, self.e, self.f),
                                   (30, 30, 40, 100, 450, 50))
        }
        self.edges = {}
        for u, v, state in ((self.a, self.b, UNTESTED), (self.b, self.c, PROBLEM),
                            (self.c, self.d, WARNING), (self.d, self.c, PASSED),
                            (self.e, self.f, UNTESTED)):
            self.edges[edge_id(u, v)] = {
                "source": u, "target": v, "status": state,
                "geometric_flags": [u] if state == WARNING else [],
                "observations": [{"success": True}, {"success": True}] if state == PASSED else [],
            }

    def test_scc_and_loss_are_separate_from_excluded_edges(self):
        assessment = assess_network(self.lanes, self.edges, 300, self.a)
        exploration = assessment["policies"]["exploration"]
        self.assertIn([self.c, self.d], exploration["strong_components"])
        self.assertEqual(assessment["excluded_experimental_edges"], [edge_id(self.b, self.c)])
        self.assertEqual(exploration["reference"]["lost_from_baseline"], [self.c, self.d])
        self.assertEqual(exploration["reference"]["reachable_sinks"], [self.b])
        self.assertEqual(exploration["reference"]["reachable_edges"], 1)
        self.assertEqual(assessment["policies"]["conservative"]["edge_count"], 1)

    def test_long_acyclic_start_remains_eligible(self):
        candidates = assess_network(self.lanes, self.edges, 300)["candidates"]
        self.assertTrue(candidates[self.e]["eligible"])
        self.assertEqual(candidates[self.e]["finite_distance_before_sink_m"], 440)
        self.assertFalse(candidates[self.a]["eligible"])
        self.assertEqual(candidates[self.a]["finite_distance_before_sink_m"], 20)
        self.assertFalse(candidates[self.f]["eligible"])
        self.assertTrue(candidates[self.c]["eligible"])
        self.assertEqual(candidates[self.c]["reachable_statuses"][WARNING], 1)

    def test_seeded_choices_only_use_eligible_starts(self):
        candidates = assess_network(self.lanes, self.edges, 300)["candidates"]
        picks = {choose_spawn(candidates, seed) for seed in range(30)}
        self.assertEqual(picks, {self.c, self.d, self.e})
        self.assertEqual(choose_spawn(candidates, 42),
                         choose_spawn(dict(reversed(list(candidates.items()))), 42))
        self.assertIsNone(choose_spawn({self.a: candidates[self.a]}, 42))

    def test_premature_no_fall_is_not_success(self):
        summary = {
            "status": "completed", "fall": None, "collisions": 0, "stuck": False,
            "finish_reason": None, "excluded_entries": [], "invalid_frames": 0,
            "duration_s": 59.95, "distance_before_fall_m": 410,
            "observed_transitions": [{"id": edge_id(self.c, self.d)}],
        }
        self.assertTrue(assess_navigation(summary, 60, .05, 300)["success"])
        summary.update(finish_reason="no_allowed_continuation", duration_s=3.05,
                       distance_before_fall_m=16.65)
        result = assess_navigation(summary, 60, .05, 300)
        self.assertFalse(result["success"])
        self.assertEqual(set(result["reasons"]),
                         {"no_allowed_continuation", "premature_end", "insufficient_distance"})
        summary.update(collisions=1, stuck=True, fall={"elapsed_s": 1.0},
                       excluded_entries=[{"id": edge_id(self.b, self.c)}])
        self.assertTrue({"fall", "collision", "stalled", "excluded_entry"}
                        <= set(assess_navigation(summary, 60, .05, 300)["reasons"]))
