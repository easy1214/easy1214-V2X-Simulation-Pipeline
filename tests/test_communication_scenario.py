import copy
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"sionna"))
from channel_metrics import free_space_pathloss_db
from communication_scenario import Scenario, choose_reference_vehicle, select_rsu, stationary_endpoint
from mobility_replay import C_M_S, calculate, inspect_frames

ANTENNA={"pattern":"iso","polarization":"V","orientation_rad":[0,0,-math.pi/2]}


class ScenarioTests(unittest.TestCase):
    def config(self):
        return {"rate_hz":5,"scenario":{"mode":"v2i","link":["auto","rsu1"],
                                        "rsu_height_m":6,"frequency_hz":5.9e9,"antenna":ANTENNA}}

    def test_scenario_rejects_mismatches(self):
        config=self.config()
        self.assertEqual(Scenario.from_config(config,["v1","v2"],ANTENNA).rsu_height_m,6.)
        self.assertEqual(Scenario.from_config({"rate_hz":5},["v1","v2"],ANTENNA).mode,"v2v")
        for key,value in (("frequency_hz",59e9),("link",["v1","v1"]),("link",["absent","rsu1"]),
                          ("rsu_height_m",0),("antenna",dict(ANTENNA,polarization="H"))):
            bad=copy.deepcopy(config)
            bad["scenario"][key]=value
            with self.assertRaises(ValueError):
                Scenario.from_config(bad,["v1","v2"],ANTENNA)

    def test_roadside_ranking_is_geometry_only_and_deterministic(self):
        candidates=[dict(id="b",status="ok",center_distance_m=4),
                    dict(id="blocked",status="building_clearance",center_distance_m=1),
                    dict(id="a",status="ok",center_distance_m=4)]
        self.assertEqual(select_rsu(candidates)["id"],"a")
        self.assertEqual(select_rsu(list(reversed(candidates)))["id"],"a")
        with self.assertRaises(ValueError):
            select_rsu(candidates[1:2])

    def test_stationary_endpoint_and_validity_ranking(self):
        origin=[0,6,0]
        rsu=stationary_endpoint(origin)
        endpoints={1:{"v1":dict(antenna=(10,1,0),status="ok"),"v2":dict(antenna=(5,1,0),status="ok")},
                   2:{"v1":dict(antenna=(12,1,0),status="ok"),"v2":dict(antenna=None,status="missing_vehicle")}}
        self.assertEqual(choose_reference_vehicle(endpoints,rsu)[0]["vehicle_id"],"v1")
        origin[1]=0
        self.assertEqual(rsu["antenna"],(0,6,0))
        with self.assertRaises(ValueError):
            stationary_endpoint([0,np.nan,0])

    def test_stationary_link_is_stable_across_frames(self):
        from types import SimpleNamespace
        rsu=stationary_endpoint([0,6,0])
        def solve(mobile,fixed):
            d=math.dist(mobile,fixed)
            return SimpleNamespace(
                a=(np.full((1,1,1,1,1),.001),np.zeros((1,1,1,1,1))),
                tau=np.array([[[d/C_M_S]]]),valid=np.ones((1,1,1),dtype=bool),
                synthetic_array=True,interactions=np.zeros((1,1,1,1),dtype=int))
        for i,x in enumerate((3.,4.)):
            frame=dict(frame=1+i,world_id=7,elapsed_s=i*.05,simulation_time_s=i*.05)
            result=calculate(frame,{"v1":{"antenna":[x,2,0],"status":"ok"},"rsu1":rsu},solve,rx_id="rsu1")
            d=math.hypot(x,4)
            self.assertEqual((result["status"],result["link_id"],result["rx_position_m"]),("ok","v1->rsu1",(0,6,0)))
            self.assertAlmostEqual(result["distance_m"],d)
            self.assertAlmostEqual(result["fspl_db"],free_space_pathloss_db(d))
        self.assertEqual(calculate(frame,{"rsu1":rsu},solve,rx_id="rsu1")["status"],"invalid_geometry")

    def test_fleet_frame_v2_validates_all_six_pairs(self):
        from itertools import combinations
        ids=["v1","v2","v3","v4"]
        frame=dict(frame=4,world_id=5,elapsed_s=0,simulation_time_s=1,schema_version=2,
                   vehicles=[dict(vehicle_id=k,actor_id=i,frame=4,elapsed_s=0,valid=True,
                                  position=[i,0,0],orientation_deg=[0,0,0]) for i,k in enumerate(ids)])
        frame["pairs"]=[dict(vehicle_ids=[a,b],distance_3d_m=ids.index(b)-ids.index(a))
                        for a,b in combinations(ids,2)]
        actors=dict(zip(ids,range(4)))
        self.assertEqual(inspect_frames([frame],actors,1)[0][1],{})
        frame["pairs"].pop()
        with self.assertRaisesRegex(ValueError,"Missing synchronized vehicle pair"):
            inspect_frames([frame],actors,1)


if __name__=="__main__":
    unittest.main()
