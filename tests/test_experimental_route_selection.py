from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from experimental_route_selection import forward_route, plan_route, reached_goal


def waypoint(road, station, lane=-1, section=0):
    return SimpleNamespace(road_id=road, section_id=section, lane_id=lane,
                           s=station, lane_type="Driving")


class ExperimentalRoutesTests(unittest.TestCase):
    def test_selects_alternative_when_connector_is_excluded(self):
        start, forbidden, alternative, goal = [(r, 0, -1) for r in range(4)]
        edges = [(start, forbidden), (start, alternative), (forbidden, goal),
                 (alternative, goal), (goal, start)]
        self.assertEqual(forward_route(edges, start, goal), [start, forbidden, goal])
        self.assertEqual(forward_route(reversed(edges), start, goal, [(1, -1)]),
                         [start, alternative, goal])
        self.assertIsNone(forward_route(edges, start, goal, [(1, -1), (2, -1)]))

    def test_exclusion_is_lane_specific_and_can_block_goal(self):
        start, goal = (1001, 0, -2), (1390, 0, -1)
        self.assertEqual(forward_route([(start, goal)], start, goal, [(1390, -2)]), [start, goal])
        self.assertIsNone(forward_route([(start, goal)], start, goal, [(1390, -1)]))
        self.assertIsNone(forward_route([(goal, start)], start, goal))

    def test_goal_requires_the_exact_lane_and_correct_station_direction(self):
        self.assertFalse(reached_goal(None, waypoint(12, 3)))
        self.assertFalse(reached_goal(waypoint(12, 4, section=1), waypoint(12, 3)))
        self.assertFalse(reached_goal(waypoint(12, 4, lane=-2), waypoint(12, 3)))
        self.assertTrue(reached_goal(waypoint(12, 3.2), waypoint(12, 3)))
        self.assertTrue(reached_goal(waypoint(12, 2.8, lane=1), waypoint(12, 3, lane=1)))
        self.assertFalse(reached_goal(waypoint(12, 3.2, lane=1), waypoint(12, 3, lane=1)))

    def test_sampler_keeps_short_connector_and_drops_points_past_goal(self):
        before, connector, after = waypoint(1, 1), waypoint(2, 0.01), waypoint(3, 0.01)
        goal = waypoint(3, 5)
        road_map = SimpleNamespace(
            get_topology=lambda: [(before, connector), (connector, after)],
            generate_waypoints=lambda _: [waypoint(1, 0), waypoint(1, 2),
                                           waypoint(3, 4), waypoint(3, 6)],
        )
        lanes, points = plan_route(road_map, before, goal)
        self.assertEqual([x[0] for x in lanes], [1, 2, 3])
        self.assertEqual([(point.road_id, point.s) for point in points],
                         [(1, 2), (2, 0.01), (3, 4), (3, 5)])
        with self.assertRaises(ValueError):
            plan_route(road_map, waypoint(3, 6), goal)
