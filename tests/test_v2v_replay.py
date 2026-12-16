import copy
import hashlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"sionna"))
from coordinate_transform import Similarity
from mobility_replay import (
    C_M_S, LINK_ID, calculate, inspect_frames, metric_comparison, pose_arrays,
    require_file_hashes, sample_indices,
)


def sample_frames():
    return [dict(world_id=7,frame=10+i,elapsed_s=i*.05,simulation_time_s=3+i*.05,
                 distance_3d_m=3.,vehicles=[
                     dict(vehicle_id=key,actor_id=actor,frame=10+i,elapsed_s=i*.05,
                          position=[x,0,0],orientation_deg=[0,0,0],valid=True)
                     for key,actor,x in (("v1",81,0),("v2",82,3))]) for i in range(3)]


def paths(lengths, reflection=0):
    count=len(lengths)
    return SimpleNamespace(
        a=(np.full((1,1,1,1,count),.001),np.zeros((1,1,1,1,count))),
        tau=np.array(lengths,dtype=float).reshape((1,1,count))/C_M_S,
        valid=np.ones((1,1,count),dtype=bool),synthetic_array=True,
        interactions=np.full((1,1,1,count), reflection),
    )


class ReplayTests(unittest.TestCase):
    def test_artifact_hash_rejects_reuse_after_change(self):
        def digest(path):
            return {"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/"input"
            p.write_bytes(b"scene")
            entries={"scene":{"path":str(p),**digest(p)}}
            self.assertEqual(require_file_hashes(entries,digest),{"scene":p})
            p.write_bytes(b"different scene")
            with self.assertRaisesRegex(ValueError,"Checksum mismatch"):
                require_file_hashes(entries,digest)

    def test_sampling_matches_grid_repeatably(self):
        self.assertEqual(list(sample_indices(12,5)),[0,4,8])
        self.assertEqual(list(sample_indices(45,1)),[0,20,40])
        self.assertEqual(list(sample_indices(1200,5)),list(sample_indices(1200,5)))
        with self.assertRaises(ValueError):
            sample_indices(12,3)

    def test_frame_integrity_and_invalid_poses(self):
        frames=sample_frames()
        actors={"v1":81,"v2":82}
        self.assertEqual(inspect_frames(frames,actors,3)[0][1],{})
        for change in (lambda f:f[1].update(frame=10), lambda f:f[1].update(frame=12),
                       lambda f:f[1].update(schema_version=9), lambda f:f[1].update(elapsed_s=.051),
                       lambda f:f[1]["vehicles"][0].update(frame=10),
                       lambda f:f[1]["vehicles"][1].update(actor_id=81)):
            bad=copy.deepcopy(frames)
            change(bad)
            with self.assertRaises(ValueError):
                inspect_frames(bad,actors,3)
        frames[1]["vehicles"][0]["position"]=[np.nan,0,0]
        frames[1]["vehicles"].pop()
        self.assertEqual(inspect_frames(frames,actors,3)[1][1],
                         {"v1":"invalid_pose","v2":"missing_vehicle"})
        with self.assertRaises(ValueError):
            inspect_frames(frames[:-1],actors,3)

    def test_transform_uses_documented_offset_and_does_not_mutate_input(self):
        original=[[1,2,3]]
        actor,antenna=pose_arrays(Similarity(np.diag([1,-1,1]),[5,0,0]),original,
                                 [[0,90,0]],[1,0,2],[0,0,.3])
        np.testing.assert_allclose(actor,[[6,-2,3.3]])
        np.testing.assert_allclose(antenna,[[6,-3,5.3]])
        self.assertEqual(original,[[1,2,3]])

    def test_link_solver_status_and_consistency(self):
        frame=sample_frames()[0]
        ends={"v1":{"antenna":[0,0,0],"status":"ok"},"v2":{"antenna":[3,0,0],"status":"ok"}}
        direct=calculate(frame,ends,lambda *_:paths([3]))
        self.assertEqual((direct["link_id"],direct["frame"],direct["connection"]),(LINK_ID,10,"direct"))
        self.assertAlmostEqual(direct["pathloss_db"],60)
        indirect=calculate(frame,ends,lambda *_:paths([4],1))
        self.assertEqual(indirect["connection"],"indirect")
        self.assertFalse(indirect["direct_path"])
        missing=calculate(frame,ends,lambda *_:paths([]))
        self.assertEqual((missing["status"],missing["num_paths"],missing["pathloss_db"]),("no_paths",0,None))
        self.assertTrue(metric_comparison(missing,missing,0,0))
        self.assertFalse(metric_comparison(direct,indirect,1,1))
        bad=calculate(frame,ends,lambda *_:paths([2]))
        self.assertEqual(bad["status"],"calculation_error")
        def broken(*_):
            raise RuntimeError("controlled failure")
        self.assertEqual(calculate(frame,ends,broken)["status"],"calculation_error")
        ends["v2"]["status"]="missing_road_mesh"
        self.assertEqual(calculate(frame,ends,broken)["status"],"invalid_geometry")


if __name__=="__main__":
    unittest.main()
