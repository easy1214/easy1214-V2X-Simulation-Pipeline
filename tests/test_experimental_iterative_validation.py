import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from experimental_iterative_validation import (
    complete_recording, fall_attribution, network_snapshot, outcomes, replay_key, stop_reason,
    trajectory_signature, update_edges,
)
from experimental_map_validation import PROBLEM, UNCERTAIN, WARNING, allowed_edges
from experimental_spawn_selection import assess_network
from supervise_map_validation import partial_progress, progress_token, stall_reason
from map_manifest import write_manifest


A, B, C = "1:0:-1", "2:0:-1", "3:0:-1"
LINK = f"{A}>{B}"


def row(frame, elapsed, lane):
    exact = {"road_id": int(lane[0]), "section_id": 0, "lane_id": -1} if lane else None
    return {"frame": frame, "elapsed_s": elapsed, "exact_driving": exact, "position": [1., 2., 0.]}


class IterationTests(unittest.TestCase):
    def setUp(self):
        self.edges = {LINK: {"source": A, "target": B, "status": WARNING,
                             "geometric_flags": [B], "observations": []}}
        self.summary = {"status": "completed", "fall": {"elapsed_s": 2.5,
                        "reference_waypoint": {"road_id": 3, "section_id": 0, "lane_id": -1}},
                        "lane_loss_s": 2.3, "deviation_s": 2.35, "collisions": 0}
        self.rows = [row(100, 1.0, A), row(101, 1.05, A), row(102, 1.1, B), row(103, 1.15, B)]

    def test_graph_changes_only_on_confirmed_compatible_repeat(self):
        diagnosis = fall_attribution(self.summary, self.rows, self.edges)
        self.assertEqual(diagnosis["candidate_edge"], LINK)
        self.assertEqual(replay_key(diagnosis), f"edge:{LINK}")
        first = {"iteration_id": "first", "repeat_group": "same"}
        update_edges(self.edges, diagnosis, first, self.summary)
        self.assertEqual(self.edges[LINK]["status"], UNCERTAIN)
        self.assertIn(LINK, allowed_edges(self.edges, "exploration"))
        self.assertIsNone(update_edges(self.edges, diagnosis, first, self.summary))
        update_edges(self.edges, diagnosis, {"iteration_id": "other", "repeat_group": "different"}, self.summary)
        self.assertEqual(self.edges[LINK]["status"], UNCERTAIN)
        update_edges(self.edges, diagnosis, {"iteration_id": "second", "repeat_group": "same"}, self.summary)
        self.assertEqual(self.edges[LINK]["status"], PROBLEM)
        self.assertNotIn(LINK, allowed_edges(self.edges, "exploration"))
        lanes = {key: {"start_s": 0., "end_s": 600., "spawn_candidate": True,
                        "geometry_status": WARNING} for key in (A, B)}
        snapshot = network_snapshot(assess_network(lanes, self.edges, 500))
        self.assertEqual(stop_reason(snapshot, min_starts=1, min_reach=2, min_branches=0),
                         "no_eligible_spawn")

    def test_gapped_labels_and_collision_are_kept_as_uncertainty(self):
        self.rows[1]["exact_driving"] = None
        diagnosis = fall_attribution(self.summary, self.rows, self.edges)
        self.assertEqual(diagnosis["decision"], "inconclusive")
        self.assertEqual(replay_key(diagnosis), f"area:{B}")
        self.summary["collisions"] = 1
        self.rows[1] = row(101, 1.05, A)
        diagnosis = fall_attribution(self.summary, self.rows, self.edges)
        self.assertEqual(diagnosis["decision"], "inconclusive")
        self.assertTrue(diagnosis["collision_alternative"])

    def test_technical_error_cannot_update_or_replay(self):
        self.summary["status"] = "frame_progress_timeout"
        diagnosis = fall_attribution(self.summary, self.rows, self.edges)
        self.assertIsNone(replay_key(diagnosis))
        self.assertIsNone(update_edges(self.edges, diagnosis, {"iteration_id": "attempt"}, self.summary))
        self.assertEqual(self.edges[LINK]["observations"], [])

    def test_stop_for_low_coverage_even_with_available_spawn(self):
        snapshot = {"eligible_starts": [A], "reach_from_start": {A: 19}, "branch_sections": 2}
        self.assertEqual(stop_reason(snapshot, min_starts=1, min_reach=20, min_branches=2),
                         "network_below_minimum")
        self.assertIsNone(stop_reason(snapshot, min_starts=1, min_reach=19, min_branches=2))

    def test_qualification_requires_several_success_seeds_and_repeat(self):
        signature = trajectory_signature(self.rows)
        item = {"seed": 42, "spawn": A, "acceptance": {"success": True},
                "network_before": {"excluded": []}, "pose_signature": signature}
        other = dict(item, seed=17)
        self.assertFalse(outcomes([item, other], 2)["qualified"])
        self.assertTrue(outcomes([item, other, item.copy()], 2)["qualified"])
        self.assertFalse(outcomes([item, other, dict(item, pose_signature="other")], 2)["qualified"])

    def test_recording_requires_all_ticks_in_order_and_finite_poses(self):
        rows = [row(i+100, i*0.05, A) for i in range(1200)]
        self.assertTrue(complete_recording(rows, 60.0, 0.05))
        self.assertFalse(complete_recording(rows[:-1], 60.0, 0.05))
        rows[500]["frame"] += 1
        self.assertFalse(complete_recording(rows, 60.0, 0.05))
        rows[500]["frame"] -= 1
        rows[500]["position"][2] = float("nan")
        self.assertFalse(complete_recording(rows, 60.0, 0.05))

    def test_watchdog_uses_real_progress_and_records_partial_sim_time(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder/"trial").mkdir()
            active = {"name": "trial", "seed": 42}
            write_manifest(folder/"active_trial.json", active)
            self.assertEqual(progress_token(folder), (active, None))
            self.assertEqual(stall_reason(active, None, 70, 12, 70), "trial_setup_timeout")
            (folder/"trial"/"frames.jsonl").write_text('{"elapsed_s": 6.7}\n{"partial":')
            _, size = progress_token(folder)
            self.assertIsNone(stall_reason(active, size, 11, 12, 70))
            self.assertEqual(stall_reason(active, size, 12, 12, 70), "frame_progress_timeout")
            self.assertEqual(partial_progress(folder, active)["last_simulation_elapsed_s"], 6.7)
