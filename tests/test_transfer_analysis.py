"""Static transfer inputs, geometry screening and reproducible test selection."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from analyze_transfer_map import analyze, check_binding, load_plan, osm_inventory, plan_cases, width_min
from freeze_transfer_plan import mesh_support
from map_manifest import file_identity
from validate_transfer_world import compare_readback


def width(a,b=0,c=0,d=0):
    return dict(sOffset=0,a=a,b=b,c=c,d=d)


def fixture(ids):
    root=ET.Element("OpenDRIVE")
    points={}
    for n,road_id in enumerate(ids):
        road=ET.SubElement(root,"road",id=str(road_id),length="30",junction="-1")
        plan=ET.SubElement(road,"planView")
        g=ET.SubElement(plan,"geometry")
        if n==0:
            ET.SubElement(g,"arc",curvature=".2")
        else:
            ET.SubElement(g,"line")
        lane_parent=ET.SubElement(ET.SubElement(ET.SubElement(road,"lanes"),"laneSection",s="0"),"right")
        lane=ET.SubElement(lane_parent,"lane",id="-1",type="driving")
        ET.SubElement(lane,"width",**{k:str(v) for k,v in width(2.4 if n==0 else 3.2).items()})
        def waypoint(s,n=n,road_id=road_id):
            transform=SimpleNamespace(location=SimpleNamespace(x=n*30+s,y=n*20.,z=0.),
                                      rotation=SimpleNamespace(yaw=0))
            return SimpleNamespace(road_id=road_id,section_id=0,lane_id=-1,lane_type="Driving",transform=transform)
        points[road_id]=waypoint

    topology=[(points[a](29.9),points[b](.1)) for a,b in zip(ids,ids[1:])]
    # Close a cycle in the first component and leave the final lane isolated.
    topology = topology[:-1]+[(points[ids[-2]](29.9),points[ids[0]](.1))]
    map_api=SimpleNamespace(get_topology=lambda:topology,
                            get_waypoint_xodr=lambda road,_,station:points[road](station))
    return analyze(root,map_api)


class TransferTests(unittest.TestCase):
    def test_graph_is_id_independent_and_no_static_warning_becomes_an_exclusion(self):
        for ids in ((5,18,42),(2071,3062,9003,17001,21354)):
            with self.subTest(ids=ids):
                inventory=fixture(ids)
                self.assertEqual(len(inventory["lanes"]),len(ids))
                self.assertEqual(inventory["network"]["weak_component_sizes"],[len(ids)-1,1])
                self.assertEqual(inventory["assessment"]["excluded_experimental_edges"],[])
                self.assertEqual(inventory["assessment"]["policies"]["conservative"]["edge_count"],0)
                edge=inventory["edges"][f"{ids[0]}:0:-1>{ids[1]}:0:-1"]
                self.assertIn("tight_reference_arc",edge["geometric_features"])
                self.assertIn("narrow_width",edge["geometric_features"])
                self.assertEqual(edge["mobility_status"],"untested")

    def test_plan_repeats_are_bounded_and_routes_are_directed(self):
        inventory=fixture((110,245,973,1523,2066))
        identity={"osm_sha256":"a","xodr_sha256":"b","scene_sha256":"c"}
        plan=plan_cases(inventory,identity)
        self.assertEqual(plan,plan_cases(inventory,identity))
        self.assertGreater(len(plan["discovery"]),0)
        self.assertLessEqual(len(plan["discovery"])+plan["repeat_rules"]["problem_max"]+
                             plan["repeat_rules"]["success_max"],12)
        self.assertFalse(plan["executed"])
        for case in plan["discovery"]:
            self.assertTrue(all(f"{a}>{b}" in inventory["edges"] for a,b in zip(case["path"],case["path"][1:])))
            self.assertEqual(case["target_edge"],">".join(case["path"][-2:]))

    def test_candidate_filter_and_hard_horizontal_separation(self):
        inventory=fixture((110,245,973,1523,2066))
        plan=plan_cases(inventory,{},minimum_separation_m=60.,
                        qualify=lambda case: {"witness_checked":True} if case["start_lane"]!="110:0:-1" else None)
        from itertools import combinations
        from math import dist
        self.assertTrue(all(case["witness_checked"] and case["start_lane"]!="110:0:-1" for case in plan["discovery"]))
        self.assertTrue(all(dist(a["position_m"][:2],b["position_m"][:2])>=60.
                            for a,b in combinations(plan["discovery"],2)))

    def test_static_surface_requires_road_height_and_counts_api_errors(self):
        world={"rays":[{"lane":"a","point":[0,0,0],"hits":[{"label":"NONE","position":[0,0,0]}]},
                       {"lane":"b","point":[0,0,0],"hits":[{"label":"Roads","position":[0,0,1]}]},
                       {"lane":"c","point":[0,0,0],"hits":None}]}
        lanes,counts=mesh_support(world)
        self.assertEqual(lanes,{"a"})
        self.assertEqual(counts,{"samples":3,"plausible_hits":1,"api_errors":1,"fraction":1/3})

    def test_binding_refuses_other_maps_another_analysis_and_unversioned_data(self):
        identity={"osm_sha256":"o","xodr_sha256":"x","scene_sha256":"s"}
        artifact=dict(schema_version=1,identity=identity)
        check_binding(artifact,identity)
        with self.assertRaises(ValueError):
            check_binding(artifact,dict(identity,xodr_sha256="changed"))
        with self.assertRaises(ValueError):
            check_binding(dict(artifact,schema_version=0),identity)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            data=out/"analysis.json"
            data.write_text(json.dumps(artifact))
            plan=dict(artifact,analysis_sha256=file_identity(data)["sha256"])
            (out/"test_plan.json").write_text(json.dumps(plan))
            with patch("analyze_transfer_map.bind",return_value=identity):
                self.assertEqual(load_plan(out,out),plan)
                data.write_text(json.dumps(dict(artifact,malicious_exclusions=["foreign edge"])))
                with self.assertRaises(ValueError):
                    load_plan(out,out)

    def test_width_extrema_and_short_sections(self):
        self.assertAlmostEqual(width_min([width(4,-2,1)],3),3.)
        self.assertAlmostEqual(width_min([width(4,-2,1)],.5),3.25)
        self.assertIsNone(width_min([dict(width(4),sOffset=5)],2))

    def test_osm_external_relation_is_a_warning_but_unresolved_way_is_invalid(self):
        root=ET.fromstring("""<osm version="0.6"><bounds minlat="1" minlon="1" maxlat="2" maxlon="2"/>
          <node id="3" lat="0.5" lon="1.5"/><way id="4"><nd ref="3"/></way>
          <relation id="5"><member type="way" ref="6"/></relation></osm>""")
        result=osm_inventory(root)
        self.assertEqual(result["missing_relation_members"],{"way":1})
        self.assertEqual(result["actual_node_bounds"]["minlat"],.5)
        root.find("way/nd").set("ref","11")
        with self.assertRaises(ValueError):
            osm_inventory(root)

    def test_server_readback_checks_raw_bytes_and_reverses_known_widening(self):
        text="Straße"
        self.assertEqual(compare_readback(text,text.encode()),"byte_identical")
        widened="".join(chr(b if b<128 else 0xff00+b) for b in text.encode())
        self.assertEqual(compare_readback(widened,text.encode()),"byte_widening_reversed")
        with self.assertRaises(ValueError):
            compare_readback("Other road",text.encode())


if __name__=="__main__":
    unittest.main()
