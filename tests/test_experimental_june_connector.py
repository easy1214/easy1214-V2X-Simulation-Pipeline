import math
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from experimental_june_connector import Arc, Pose, audit_cubics, inside_polygon, three_arc_paths, update_connector


class ExperimentalConnectorTests(unittest.TestCase):
    def test_asymmetric_arcs_preserve_endpoint_and_join_headings(self):
        start = Pose(0, 0, 0)
        end = Pose(0, 3.2, math.pi)
        solutions = list(three_arc_paths(start, end, (2.6, 3.0, 2.7)))
        self.assertTrue(solutions)
        for arcs in solutions:
            for current, following in zip(arcs, [arc.start for arc in arcs[1:]] + [end], strict=True):
                result = current.point(current.length)
                self.assertAlmostEqual(result.x, following.x)
                self.assertAlmostEqual(result.y, following.y)
                self.assertAlmostEqual(math.remainder(result.yaw-following.yaw, math.tau), 0)

    def test_offset_arc_centers_restore_lane_center(self):
        original = Arc(Pose(1, 2, 0.3), 0.25, 2.7)
        reference = original.left_offset(1.6)
        for fraction in (0, 0.5, 1):
            actual = reference.point(reference.length*fraction).offset(-1.6)
            center = original.point(original.length*fraction)
            self.assertAlmostEqual(actual[0], center.x)
            self.assertAlmostEqual(actual[1], center.y)
        with self.assertRaises(ValueError):
            original.left_offset(4.0)

    def test_polygon_distinguishes_edge_and_outside(self):
        polygon = [(0, 0), (2, 0), (2, 2), (0, 2)]
        self.assertTrue(inside_polygon((2, 1), polygon))
        self.assertTrue(inside_polygon((1, 1), polygon))
        self.assertFalse(inside_polygon((2.01, 1), polygon))

    def test_curvature_screen_flags_inside_cubic_offset(self):
        xml = ET.fromstring("""<OpenDRIVE><road id="1390" junction="19">
          <planView><geometry><paramPoly3 bU="14.31083506" cU="-11.44866804" dU="0"
          bV="0" cV="5.72433402" dV="0" pRange="normalized"/></geometry></planView>
          <lanes><laneOffset a="3.2" b="0" c="0" d="0"/><laneSection><right>
          <lane id="-1" type="driving"><width a="3.2" b="0" c="0" d="0"/></lane>
          </right></laneSection></lanes></road></OpenDRIVE>""")
        result = audit_cubics(xml)
        self.assertEqual(result["sampled_lane_curves"], 1)
        self.assertEqual(result["findings"][0]["road"], "1390")
        self.assertAlmostEqual(result["findings"][0]["min_offset_scale"], 0, places=5)

    def test_write_preserves_lane_width_and_connections(self):
        road = ET.fromstring("""<road id="1390" junction="19" length="9">
          <link><predecessor elementId="1001"/><successor elementId="1117"/></link>
          <planView><geometry><line/></geometry></planView>
          <lanes><laneOffset a="3.2"/><laneSection><right><lane id="-1">
          <link><predecessor id="-1"/><successor id="-1"/></link><width a="3.2"/>
          </lane></right></laneSection></lanes></road>""")
        road_link = ET.tostring(road.find("link"))
        lane = ET.tostring(road.find(".//lane[@id='-1']"))
        length = update_connector(road, [Arc(Pose(0, 0, 0), 0.25, 4)], 3.2)
        self.assertAlmostEqual(length, 2.4)
        self.assertIsNone(road.find("lanes/laneOffset"))
        self.assertEqual(ET.tostring(road.find("link")), road_link)
        self.assertEqual(ET.tostring(road.find(".//lane[@id='-1']")), lane)
