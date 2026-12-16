"""Identities, projection and failure handling without a running simulator."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"sionna"))
from video_replay import (Camera, FrameJoin, check_actors, indicator_anchor, index_overlay,
                          recover_xodr_readback, validate_capture, world_points)
from render_replay_overlays import label, label_positions


class VideoReplayTests(unittest.TestCase):
    def test_map_byte_widening_roundtrip(self):
        source = "Straße"
        widened = "".join(chr(b+0xff00) if b>=128 else chr(b) for b in source.encode("utf-8"))
        self.assertEqual(recover_xodr_readback(widened),source.encode("utf-8"))

    def test_batch_index_uses_sensor_frame_not_arrival_order(self):
        join = FrameJoin()
        join.ignore(92)
        join.expect(93,{"source_frame":20213})
        join.expect(94,{"source_frame":20214})
        self.assertEqual(join.receive(94)["source_frame"],20214)
        self.assertIsNone(join.receive(92))
        with self.assertRaisesRegex(ValueError,"Missing RGB"):
            join.finish()
        self.assertEqual(join.receive(93)["source_frame"],20213)
        join.finish()
        with self.assertRaisesRegex(ValueError,"Duplicate RGB"):
            join.receive(93)
        with self.assertRaisesRegex(ValueError,"Unexpected RGB"):
            join.receive(95)
        with self.assertRaisesRegex(ValueError,"Duplicate replay"):
            join.expect(96,{"source_frame":20213})

    def test_capture_validation_detects_missing_repeated_wrong_frames(self):
        first = dict(image_index=0,source_frame=10,replay_frame=301,sensor_frame=301)
        other = dict(image_index=1,source_frame=11,replay_frame=302,sensor_frame=302)
        self.assertEqual(validate_capture([other,first],[10,11]),[first,other])
        for rows in ([first],[first,first],[first,dict(other,sensor_frame=309)],
                     [first,dict(other,image_index=4)]):
            with self.assertRaises(ValueError):
                validate_capture(rows,[10,11])

    def test_actor_and_overlay_identity(self):
        check_actors({"v2":12,"v1":19},["v1","v2"])
        for bad in ({"v1":12},{"v1":12,"v2":12}):
            with self.assertRaises(ValueError):
                check_actors(bad,["v1","v2"])
        frame = {"world_id":5,"frame":9,"elapsed_s":0.}
        raw = dict(world_id="5",frame="9",elapsed_s="0",vehicle_id="v1",rsu_id="sink",
                   link_id="v1->sink",scenario_id="F1")
        a,b = (dict(raw,model=k) for k in ("fspl","sionna_rt"))
        self.assertEqual(index_overlay([b,a],[frame],("v1",),"sink")[9,"v1","fspl"],a)
        for rows in ([a],[a,a],[a,dict(b,link_id="v2->sink")]):
            with self.assertRaises(ValueError):
                index_overlay(rows,[frame],("v1",),"sink")

    def test_world_to_camera_projection(self):
        camera = Camera(1920,1080,90)
        coords,valid = camera.project([(10,0,0),(10,5,2),(-10,0,0),(10,20,0),(0,0,0)],np.eye(4))
        np.testing.assert_allclose(coords[:2],[(960,540),(1440,348)])
        self.assertEqual(valid.tolist(),[True,True,False,False,False])
        matrix = np.eye(4)
        matrix[1,3] = -1
        np.testing.assert_allclose(camera.project([(10,1,0)],matrix)[0],[(960,540)])

    def test_indicator_uses_local_pose_and_overlapping_labels_separate(self):
        np.testing.assert_allclose(indicator_anchor([.1,.2,.6],[2,1,.75]),[.1,.2,1.9])
        np.testing.assert_allclose(world_points([5,6,7],[0,90,0],[1,0,2]),[5,7,9],atol=1e-10)
        np.testing.assert_allclose(world_points([0,0,0],[90,0,0],[0,0,2]),[-2,0,0],atol=1e-10)
        points = {"v2":(450,500),"v1":(450,500)}
        labels = label_positions(points,(450,475),(1920,1080))
        self.assertNotEqual(labels["v1"],labels["v2"])
        self.assertEqual(labels,label_positions(dict(reversed(list(points.items()))),(450,475),(1920,1080)))

    def test_invalid_visual_status_is_never_numeric(self):
        self.assertEqual(label({"status":"invalid_geometry","pathloss_db":"89","timing":"held"}),"Geometrie ungültig")
        self.assertEqual(label({"status":"missing_sample","pathloss_db":"","timing":"missing_sample"}),"Stützstelle fehlt")
        self.assertEqual(label({"status":"stale","pathloss_db":"89","timing":"stale"}),"veraltet")
        self.assertEqual(label({"status":"no_paths","pathloss_db":"","timing":"held","age_s":"0.05"}),
                         "kein Pfad · 50 ms alt")


if __name__=="__main__":
    unittest.main()
