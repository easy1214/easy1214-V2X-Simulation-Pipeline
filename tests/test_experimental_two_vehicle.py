import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from diagnose_carla_map import FallDetector
from experimental_two_vehicle import (drive, evaluate_observation, evaluate_trial, plan_pairs,
                                      shared_frame, spawn_clear, stop_intervals)
from run_experimental_map_validation import RandomWindows


def sample(key, actor_id, frame, position):
    return {"vehicle_id": key, "actor_id": actor_id, "frame": frame, "elapsed_s": 0.0,
            "valid": position is not None, "position": position, "speed_m_s": 0.0,
            "exact_driving": None, "reference_waypoint": None}


class PilotTests(unittest.TestCase):
    def test_shared_ids_and_3d_distance(self):
        snap = SimpleNamespace(frame=55, timestamp=SimpleNamespace(elapsed_seconds=3.0))
        one, two = sample("v1", 153, 55, [0, 0, 0]), sample("v2", 232, 55, [1, 2, 2])
        common = shared_frame(4, snap, 0.0, [one, two])
        self.assertEqual(common["distance_3d_m"], 3.0)
        self.assertEqual([(r["vehicle_id"], r["actor_id"]) for r in common["vehicles"]],
                         [("v1", 153), ("v2", 232)])
        self.assertIsNone(shared_frame(4, snap, 0.0, [one, dict(two, valid=False, position=None)])["distance_3d_m"])
        for bad in (dict(two, frame=54), dict(two, actor_id=153), dict(two, vehicle_id="v1")):
            with self.assertRaises(ValueError):
                shared_frame(4, snap, 0.0, [one, bad])

    def test_four_vehicle_pairs_and_invalid_endpoint(self):
        snap = SimpleNamespace(frame=55, timestamp=SimpleNamespace(elapsed_seconds=3.0))
        vehicles = [sample(f"v{i}", 200+i, 55, [0, 0, i] if i != 4 else None)
                    for i in range(1,5)]
        record = shared_frame(4, snap, 0.0, vehicles, {"v1","v2","v3","v4"})
        self.assertEqual(len(record["pairs"]), 6)
        self.assertEqual(len({tuple(p["vehicle_ids"]) for p in record["pairs"]}), 6)
        self.assertEqual(sum(p["distance_3d_m"] is None for p in record["pairs"]),3)
        self.assertEqual(record["pairs"][1]["distance_3d_m"], 2)
        with self.assertRaises(ValueError):
            shared_frame(4, snap, 0.0, vehicles[:-1], {"v1","v2","v3","v4"})

    def test_long_stop_and_verified_resumption_separate_v2x_gate(self):
        frames = []
        for i in range(1200):
            elapsed = i*.05
            speed = 0 if 300 <= i < 520 else 8
            x = .4*(i - max(0, min(i-300,220)))
            row = sample("v1", 1, i, [x,0,0])
            row.update(elapsed_s=elapsed, speed_m_s=speed, lateral_offset_m=0,
                       exact_driving={"road_id":1,"section_id":0,"lane_id":-1,"s":x})
            other = dict(row, vehicle_id="v2", actor_id=2, position=[x,30,0], speed_m_s=8)
            frames.append({"vehicles":[row,other],"distance_3d_m":30})
        details = {"vehicles":{"v1":{"collision_events":0},"v2":{"collision_events":0}}, "status":"completed"}
        result = evaluate_trial(details, frames, {}, [])
        self.assertFalse(result["mobility_pass"])
        self.assertTrue(result["v2x_pass"])
        self.assertEqual(result["vehicles"]["v1"]["stop_intervals"], [
            {"start_s":15., "frames":220, "resumed":True}])
        self.assertFalse(stop_intervals([f["vehicles"][0] for f in frames[:500]])[0]["resumed"])
        details["finish_reason"] = "no_allowed_continuation"
        self.assertFalse(evaluate_trial(details, frames, {}, [])["v2x_pass"])

    def test_pair_planning_seed_and_spawn_separation(self):
        refs = {1: {"start": [1], "positions": [[0, 0, 0], [20, 0, 0]], "roads": [1]},
                2: {"start": [2], "positions": [[100, 0, 0], [21, 0, 0]], "roads": [2]},
                3: {"start": [3], "positions": [[200, 0, 0], [200, 0, 0]], "roads": [2]}}
        plan = plan_pairs(refs, 83)
        self.assertEqual(plan, plan_pairs(dict(reversed(list(refs.items()))), 83))
        self.assertEqual({row["type"] for row in plan}, {"A", "B"})
        self.assertFalse(spawn_clear([[0, 0, 0], [2, 0, 0]], [2, 2], 0))
        self.assertFalse(spawn_clear([[0, 0, 0], [59, 0, 0]], [2, 2], 60))
        self.assertTrue(spawn_clear([[0, 0, 0], [60, 0, 0]], [2, 2], 60))

    def test_independent_rng_consumption(self):
        edges = {"a": {"source": "1:0:-1", "target": "2:0:-1"},
                 "b": {"source": "1:0:-1", "target": "3:0:-1"}}
        a, b, control = [RandomWindows(None, edges, [], seed) for seed in (17, 42, 42)]
        draws = []
        for _ in range(10):
            a.rng.random()
            draws.append(b.rng.random())
        self.assertEqual(draws, [control.rng.random() for _ in draws])

    def test_missing_and_nonfinite_observations(self):
        actor = SimpleNamespace(id=1)
        detector = FallDetector(.75, 1, 3)
        snapshot = SimpleNamespace(find=lambda _: None)
        absent, wp = evaluate_observation(actor, snapshot, None, detector, None, 1, 0)
        self.assertEqual(absent["status"], "actor_missing")
        self.assertFalse(absent["valid"])
        self.assertIsNone(wp)
        vector = SimpleNamespace(x=math.inf, y=0, z=0)
        state = SimpleNamespace(get_transform=lambda: SimpleNamespace(
            location=vector, rotation=SimpleNamespace(pitch=0, yaw=0, roll=0)),
            get_velocity=lambda: vector)
        invalid, _ = evaluate_observation(actor, SimpleNamespace(find=lambda _: state),
                                          None, detector, None, 1, 0)
        self.assertEqual(invalid["status"], "invalid_kinematics")
        self.assertIsNone(invalid["position"])

    def test_individual_failure_and_incomplete_pair(self):
        first, second = sample("v1", 1, 1, [1, 0, 0]), sample("v2", 2, 1, None)
        report = {"status": "completed", "vehicles": {
            "v1": {"collision_events": 1}, "v2": {"collision_events": 0}}}
        result = evaluate_trial(report, [{"vehicles": [first, second], "distance_3d_m": None}], {}, [])
        self.assertFalse(result["mobility_pass"])
        self.assertIn("collision", result["vehicles"]["v1"]["reasons"])
        self.assertNotIn("collision", result["vehicles"]["v2"]["reasons"])
        self.assertIn("invalid_frames", result["vehicles"]["v2"]["reasons"])
        self.assertEqual(result["valid_pair_frames"], 0)

    def test_partial_spawn_failure_cleans_earlier_actors(self):
        world, client, blueprint = Mock(), Mock(), Mock()
        actor, sensor = Mock(), Mock()
        world.spawn_actor.side_effect = [actor, sensor, RuntimeError("spawn failed")]
        saved = SimpleNamespace(synchronous_mode=False)
        settings = SimpleNamespace(synchronous_mode=False)
        world.get_settings.side_effect = [saved, settings]
        carla = SimpleNamespace(WeatherParameters=SimpleNamespace(ClearNoon="sun"), Transform=Mock())
        controllers = {"v1": Mock(), "v2": Mock()}
        starts = {key: SimpleNamespace(transform=SimpleNamespace(location=SimpleNamespace(z=0)))
                  for key in controllers}
        with tempfile.TemporaryDirectory() as path:
            with self.assertRaisesRegex(RuntimeError, "spawn failed"):
                drive(carla, client, world, None, blueprint, starts, controllers, 42,
                      Path(path), {"vehicles": {"v1": {}, "v2": {}}})
        sensor.stop.assert_called_once()
        sensor.destroy.assert_called_once()
        actor.destroy.assert_called_once()
        client.get_trafficmanager.return_value.shut_down.assert_called_once()
        self.assertEqual(world.apply_settings.call_args_list, [call(settings), call(saved)])
        world.tick.assert_not_called()


if __name__ == "__main__":
    unittest.main()
