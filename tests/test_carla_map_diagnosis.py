import io
import json
import math
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from diagnose_carla_map import (
    FallDetector, PathDriver, relative_position, scan_surface, surface_sample, waypoint_data,
)


class DiagnosisTests(unittest.TestCase):
    def test_signed_lateral_and_vertical_offsets(self):
        for yaw, point, expected in (
            (0, (6, 12, 4), (2, -1)),
            (90, (3, 10, 7), (2, 2)),
            (180, (5, 12, 5), (-2, 0)),
        ):
            with self.subTest(yaw=yaw):
                lateral, vertical = relative_position(point, (5, 10, 5), yaw)
                self.assertAlmostEqual(lateral, expected[0])
                self.assertAlmostEqual(vertical, expected[1])

    def test_missing_waypoint_and_ray_api_are_explicit(self):
        self.assertEqual(relative_position((7, 8, 9), None, 0), (None, None))
        self.assertIsNone(waypoint_data(None))
        carla = SimpleNamespace(Location=SimpleNamespace)
        result = surface_sample(carla, object(), [1, 2, 3])
        self.assertIsNone(result["hits"])
        self.assertIn("cast_ray", result["error"])

    def test_no_ray_hits_are_distinct_from_no_measurement(self):
        carla = SimpleNamespace(Location=SimpleNamespace)
        world = SimpleNamespace(cast_ray=lambda top, bottom: [])
        self.assertEqual(surface_sample(carla, world, [1, 2, 3]), {"point": [1, 2, 3], "hits": []})

    def test_fall_uses_relative_drop_speed_and_consecutive_frames(self):
        detector = FallDetector()
        self.assertEqual(detector.observe(-4, 0), "normal")
        self.assertEqual(detector.observe(0.5, -2), "normal")
        self.assertEqual(detector.observe(-0.75, -1), "fall_candidate")
        self.assertEqual(detector.observe(-0.9, -1.5), "fall_candidate")
        self.assertEqual(detector.observe(-1.0, -2), "fall_detected")
        self.assertEqual(detector.observe(-1.1, -3), "falling")

    def test_missing_and_nonfinite_data_reset_consecutive_count(self):
        for height, speed in ((None, -3), (-2, None), (math.nan, -3), (-3, math.inf)):
            with self.subTest(height=height, speed=speed):
                detector = FallDetector(required_frames=2)
                self.assertEqual(detector.observe(-2, -3), "fall_candidate")
                self.assertEqual(detector.observe(height, speed), "unassessable")
                self.assertEqual(detector.observe(-2, -3), "fall_candidate")


class ControlledDriveTests(unittest.TestCase):
    def test_steers_towards_sampled_path(self):
        path = [[0, 0], [1, 0], [2, 0], [3, 0]]
        for y in (-1, 1):
            result = PathDriver(path, 2).command([0, y, 0], 0, 0)
            self.assertLess(y * result["steer"], 0)
            self.assertLessEqual(abs(result["steer"]), 1)
            self.assertGreater(result["throttle"], 0)

    def test_advances_and_brakes_at_end(self):
        path = [[index, 0] for index in range(6)]
        driver = PathDriver(path, 2)
        result = driver.command([4.7, 0, 0], 0, 2)
        self.assertEqual(driver.index, 5)
        self.assertEqual(result["throttle"], 0)
        self.assertGreater(result["brake"], 0)

    def test_raster_includes_aligned_boundaries(self):
        carla = SimpleNamespace(Location=SimpleNamespace)
        world = SimpleNamespace(cast_ray=lambda top, bottom: [])
        output = io.StringIO()
        scan_surface(carla, world, [0.1, 0.3, -0.3, -0.1, 0, 0.1], output)
        rows = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(len(rows), 9)
        self.assertAlmostEqual(rows[-1]["point"][0], 0.3)
        self.assertAlmostEqual(rows[-1]["point"][1], -0.1)
        self.assertTrue(all(row["hits"] == [] for row in rows))
