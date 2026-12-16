"""Matrix of spatial, trace and plan rules for corridor discovery."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from corridor_evidence import (build_plan, edge_id, point_segment_distance, positive_segments,
                               regional_risk, route_probe)
from transfer_mobility_evidence import classify_trial


def rows(labels):
    out=[]
    for i,key in enumerate(labels):
        road,section,lane=map(int,key.split(":"))
        wp=dict(road_id=road,section_id=section,lane_id=lane,s=.4*i,width=3.)
        out.append(dict(frame=100+i,elapsed_s=i*.05,simulation_time_s=10+i*.05,
                        position=[.4*i,0.,0.],orientation_deg=[0.,0.,0.],exact_driving=wp,
                        reference_waypoint=wp,lateral_offset_m=.1,road_relative_height_m=.02,
                        speed_m_s=8.,status="normal",raycasts={"vehicle_xy":{"hits":[{"label":"NONE"}]}}))
    return out


class CorridorTests(unittest.TestCase):
    def test_partial_run_retains_clean_intervals_and_directed_edge_before_incident(self):
        a,b="46:0:-1","93:0:-1"
        stream=rows([a]*55+[b]*145)
        edges={edge_id(a,b):dict(source=a,target=b)}
        report=dict(id="p",collisions={"sha256":"original"},
                    summary=dict(events=[dict(kind="vertical_fall",time_s=8.5)]))
        evidence=positive_segments(stream,report,edges)
        self.assertIn(edge_id(a,b),evidence[0]["directed_edges"])
        self.assertLess(evidence[0]["end_s"],7.5)
        self.assertGreater(evidence[0]["distance_m"],50.)
        self.assertEqual(evidence[0]["surface_hits"],evidence[0]["frames"])
        self.assertEqual(positive_segments(stream,dict(report,collisions=None),edges),[])

    def test_distance_guard_applies_when_vehicle_speed_is_low(self):
        trace=rows(["100:0:-1"]*300)
        for i,row in enumerate(trace):
            row["position"][0]=.08*i
            row["speed_m_s"]=1.6
        event=dict(id="p",collisions={},summary=dict(events=[dict(kind="collision",time_s=13.)]))
        record=positive_segments(trace,event,{})[0]
        self.assertLessEqual(record["end_s"],8.0)
        self.assertGreaterEqual(record["distance_m"],12.)

    def test_area_uses_segments_and_is_not_an_exclusion(self):
        inv=dict(lanes={"5":dict(endpoint_positions_m=[[0,0,0],[100,0,0]]),
                        "8":dict(endpoint_positions_m=[[0,30,0],[100,30,0]])})
        risk=regional_risk(inv,{"5":[],"8":[]},[dict(trial="u",position=[50,0,0])])
        self.assertEqual(risk,{"5":["u"]})
        self.assertEqual(point_segment_distance([3,5],[0,0],[10,0]),5.)

    def test_seeded_directed_witness_rejects_repeated_short_loop(self):
        import random
        f={"a":["b"],"b":["c"],"c":["a"]}
        weights={edge_id(x,y):0. for x,opts in f.items() for y in opts}
        self.assertIsNone(route_probe("a",10,f,dict(a=20,b=20,c=20),weights,random.Random(1)))
        path,length=route_probe("a",180,f,dict(a=190,b=200,c=200),weights,random.Random(1))
        self.assertEqual(path,("a","b","c"))
        self.assertEqual(length,580.)

    def test_seeded_selection_is_map_independent_and_caps_number_of_starts(self):
        for offset in (120,33002):
            keys=[f"{offset+i}:0:-1" for i in range(10)]
            lanes={k:dict(start_s=0,end_s=125,junction=-1,geometry_types=["line"],spawn_candidate=True,
                          endpoint_positions_m=[[125*i,0,0],[125*(i+1),0,0]]) for i,k in enumerate(keys)}
            arcs={edge_id(a,b):dict(source=a,target=b,geometric_features=[])
                  for a,b in zip(keys,keys[1:]+keys[:1])}
            starts={k:dict(spawn=[offset+i,-1,10.],position_m=[125*i+10,0,0]) for i,k in enumerate(keys)}
            inv=dict(lanes=lanes,edges=arcs,assessment=dict(candidates=starts))
            polys={k:[] for k in keys}
            plan=build_plan(inv,polys,[],[])
            self.assertEqual(plan,build_plan(inv,polys,[],[]))
            self.assertEqual(len(plan["cases"]),6)
            self.assertTrue(all(c["target_edge"] in arcs and c["nominal_m"]>=500 for c in plan["cases"]))
            self.assertEqual(plan["excluded"],[])

    def test_technical_timeout_is_distinct_from_observed_fall(self):
        trace=rows(["100:0:-1"]*25)
        trace[-2]["status"]="fall_detected"
        summary=classify_trial(trace,[],dict(status="failed",termination="frame_watchdog"),
                dict(target_edge="s>t",path=["s","t"]),dict(seconds=60,step_s=.05,minimum_distance_m=300),{})
        self.assertEqual(summary["category"],"technical_error")
        self.assertEqual(summary["fall"]["elapsed_s"],trace[-2]["elapsed_s"])
        self.assertIsNone(summary["attribution"]["candidate_edge"])


if __name__=="__main__":
    unittest.main()
