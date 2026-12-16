import shutil
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"sionna"))
from coordinate_transform import ProjectedMapTransform, Similarity, antenna_center, carla_rotation, proper_orientation


class CoordinateTransformTests(unittest.TestCase):
    def test_identity_and_translation_for_batch_and_vectors(self):
        points = [[0, 0, 0], [1, 2, 3]]
        identity = Similarity(np.eye(3), np.zeros(3))
        np.testing.assert_array_equal(identity.forward(points), points)
        translated = Similarity(np.eye(3), [10, 20, -3])
        np.testing.assert_array_equal(translated.forward(points), [[10, 20, -3], [11, 22, 0]])
        np.testing.assert_array_equal(translated.inverse(translated.forward(points)), points)
        np.testing.assert_array_equal(translated.direction(None, points), points)

    def test_rotation_mirror_scale_and_distances(self):
        transform = Similarity([[0, -1, 0], [-1, 0, 0], [0, 0, 1]], [3,0,4], 2)
        np.testing.assert_array_equal(transform.forward([1,2,0]), [-1,-2,4])
        np.testing.assert_array_equal(transform.inverse([-1,-2,4]), [1,2,0])
        self.assertAlmostEqual(np.linalg.norm(transform.direction(None,[3,4,0])),10)
        unit_transform = Similarity(transform.basis, transform.translation)
        self.assertAlmostEqual(np.linalg.norm(unit_transform.forward([3,4,0])-unit_transform.forward([0,0,0])),5)

    def test_virtual_antenna_nonvertical_offsets_and_carla_angles(self):
        np.testing.assert_allclose(antenna_center([1,2,3],[0,0,0],[.5,-.4,1.8]),[1.5,1.6,4.8])
        np.testing.assert_allclose(antenna_center([1,2,3],[0,90,0],[.5,-.4,1.8]),[1.4,2.5,4.8])
        np.testing.assert_allclose(antenna_center([0,0,0],[90,0,0],[1,0,2]),[-2,0,1],atol=1e-12)
        np.testing.assert_allclose(antenna_center([0,0,0],[0,0,90],[0,1,2]),[0,2,-1],atol=1e-12)
        # Cross-checked with carla.Transform.get_matrix() from installed API.
        np.testing.assert_allclose(carla_rotation([15,30,25]), [
            [.83651626,-.35842657,-.41445246],
            [.48296291,.83957636,.24871328],
            [.25881904,-.40821791,.87542605]],atol=1e-7)

    def test_proper_orientation_preserves_physical_up_under_mirror(self):
        reflected = Similarity(np.diag([1,-1,1]), [0,0,0])
        frame = proper_orientation(reflected,[0,0,0],[0,90,0])
        self.assertAlmostEqual(np.linalg.det(frame),1)
        np.testing.assert_allclose(frame[:,0],[0,-1,0],atol=1e-12)
        np.testing.assert_allclose(frame[:,2],[0,0,1],atol=1e-12)

    def test_invalid_values_and_identity_mismatch(self):
        with self.assertRaises(ValueError):
            Similarity(np.ones((3,3)),[0,0,0])
        with self.assertRaises(ValueError):
            Similarity(np.eye(3),[0,0,0],0)
        with self.assertRaises(ValueError):
            Similarity(np.eye(3),[0,0,0]).forward([np.nan,1,2])
        with self.assertRaises(ValueError):
            antenna_center([0,0,0],[0,np.inf,0],[0,0,1])
        manifest = {"schema_version":1,"identities":{"osm":"a","xodr":"b","scene":"c"}}
        with self.assertRaises(ValueError):
            ProjectedMapTransform.from_manifest(manifest,osm_sha256="a",xodr_sha256="b",scene_sha256="changed")

    @unittest.skipUnless(shutil.which("cct"), "PROJ CLI not installed")
    def test_metric_projected_roundtrip(self):
        # The central meridian of WGS84 UTM zone 32 crosses E=500000 m, N=0 m.
        proj = ProjectedMapTransform(
            Similarity(np.diag([1,-1,1]),[500000,0,0]),
            Similarity(np.eye(3),[0,0,0]),
            ["+proj=pipeline","+step","+inv","+proj=utm","+zone=32","+ellps=WGS84",
             "+step","+proj=tmerc","+lon_0=9","+lat_0=0","+R=6378137"])
        np.testing.assert_allclose(proj.forward([0,0,2]),[0,0,2],atol=1e-8)
        points = [[0,0,0],[720,-580,1.5],[-40,200,30]]
        np.testing.assert_allclose(proj.inverse(proj.forward(points)),points,atol=1e-8)
        np.testing.assert_allclose(proj.direction([0,0,0],[0,0,1]),[0,0,1],atol=1e-8)


if __name__ == "__main__":
    unittest.main()
