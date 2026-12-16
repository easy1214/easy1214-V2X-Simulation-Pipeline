import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import unittest
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from experimental_map_validation import (
    PASSED, PROBLEM, RULE_VERSION, UNCERTAIN, UNTESTED, WARNING, allowed_edges, classification,
    graph_statistics, observation, profile_key, random_prefix, reachable_from, require_compatible,
    section_evidence, static_inventory, test_order,
)
from run_experimental_map_validation import RandomWindows


def connection(source, target, status=UNTESTED, geometric_flags=(), observations=()):
    return {"source": source, "target": target, "status": status,
            "geometric_flags": geometric_flags, "observations": list(observations)}


class MapValidationTests(unittest.TestCase):
    def setUp(self):
        self.edges = {"a>b": connection("a", "b", PROBLEM),
                      "a>c": connection("a", "c", WARNING, ("c",)),
                      "b>a": connection("b", "a"),
                      "c>a": connection("c", "a", PASSED, observations=[
                          {"success":True}, {"success": True}]),
                      "c>d": connection("c", "d", PASSED, observations=[{"success": True}])}

    def test_inventory_builds_lane_sections_widths_and_scoped_edges(self):
        xml = ET.fromstring("""<OpenDRIVE><road id="1" length="20" junction="-1">
          <planView><geometry><line/></geometry></planView><lanes><laneSection s="0"><right>
          <lane id="-1" type="driving"><width a="3.2"/></lane><lane id="-2" type="shoulder"/>
          </right></laneSection><laneSection s="10"><right><lane id="-1" type="driving"/>
          </right></laneSection></lanes></road></OpenDRIVE>""")
        result = static_inventory(xml,[("1:0:-1","1:1:-1"),("1:0:-1","1:0:-2")])
        self.assertEqual(list(result["lanes"]),["1:0:-1","1:1:-1"])
        self.assertEqual(result["lanes"]["1:0:-1"]["end_s"],10)
        self.assertEqual(result["lanes"]["1:0:-1"]["width_polynomials"],[{"a":"3.2"}])
        self.assertEqual(list(result["edges"]),["1:0:-1>1:1:-1"])
        self.assertEqual(result["shoulder_lanes"],1)

    def test_classification_requires_association_and_repeated_failure(self):
        key="a>b"
        outcome={"observed_transitions":[{"id":key,"time_s":1.0}],
                 "fall":{"elapsed_s":3},"goal_reached":False,"invalid_frames":0,
                 "collisions":0,"lane_loss_s":2,"deviation_s":None}
        evidence=observation(key,outcome,{"seed":7})
        self.assertEqual(classification(connection("a","b",observations=[evidence])),UNCERTAIN)
        self.assertEqual(classification(connection("a","b",observations=[evidence,evidence])),PROBLEM)
        unrelated=observation("a>c",outcome,{"seed":7})
        self.assertEqual(classification(connection("a","c",observations=[unrelated,unrelated])),UNCERTAIN)
        self.assertEqual(classification(connection("a","b",geometric_flags=("b",))),WARNING)

    def test_lane_interval_does_not_inherit_connection_failure(self):
        probe = {"success": False, "conditions":{"trial":"t"},
                 "metrics":{"section_station_ranges":{"a":[1,4,8]}}}
        records = section_evidence({"a":{"geometry_status":UNTESTED}},
                                   {"a>b":connection("a","b",PROBLEM,observations=[probe])})
        self.assertEqual(records["a"]["status"],UNCERTAIN)
        self.assertEqual(records["a"]["intervals"][0]["s_max"],4)

    def test_budget_order_is_seeded_prioritised_and_unique(self):
        lanes = {key:{"spawn_candidate":key!="b"} for key in "abcd"}
        result=test_order(lanes,self.edges,42)
        self.assertEqual(result,test_order(lanes,dict(reversed(list(self.edges.items()))),42))
        self.assertEqual(result[0],"a>c")
        self.assertEqual(len(result),len(set(result)))
        self.assertNotIn("b>a",result)

    def test_modes_dead_ends_and_directed_reach(self):
        allowed=allowed_edges(self.edges,"exploration")
        self.assertNotIn("a>b",allowed)
        self.assertIn("a>c",allowed)
        self.assertEqual(set(allowed_edges(self.edges,"conservative")),{"c>a"})
        graph=graph_statistics("abcd",allowed)
        self.assertEqual(graph["directed_dead_ends"],["d"])
        self.assertEqual(reachable_from("d",allowed),{"d"})
        self.assertEqual(random_prefix("d",allowed,random.Random(1)),["d"])
        self.assertEqual(random_prefix("a",allowed,random.Random(1),2),["a","c","a"])

    def test_random_seed_repeats_and_branches(self):
        paths=[random_prefix("a",self.edges,random.Random(seed)) for seed in range(10)]
        self.assertGreater(len({tuple(p) for p in paths}),1)
        self.assertEqual(paths[0],random_prefix("a",dict(reversed(list(self.edges.items()))),random.Random(0)))

    def test_empty_continuation_can_be_reported_before_spawning(self):
        start = SimpleNamespace(road_id=1, section_id=0, lane_id=-1)
        waypoints = SimpleNamespace(coordinates=lambda path, _: [])
        navigation = RandomWindows(waypoints, {}, (), 42)
        report = {}
        self.assertFalse(navigation.prepare(start, report))
        self.assertEqual(report["navigation_finish"], "no_allowed_continuation")
        self.assertEqual(report["path_windows"], [])

    def test_missing_traffic_manager_action_buffer_is_advisory(self):
        start = SimpleNamespace(road_id=1, section_id=0, lane_id=-1)
        target = SimpleNamespace(road_id=2, section_id=0, lane_id=-1)
        loc = SimpleNamespace(x=1.0, y=2.0, z=3.0)
        waypoints = SimpleNamespace(coordinates=lambda path, _: [loc] if len(path)>1 else [])
        navigation = RandomWindows(waypoints, {"1:0:-1>2:0:-1": connection("1:0:-1", "2:0:-1")},
                                   {"2:0:-1>3:0:-1"}, 42)

        def absent_buffer(_):
            raise IndexError("_Map_base::at")

        tm = SimpleNamespace(set_path=lambda *args: None, get_all_actions=absent_buffer)
        report = {}
        self.assertTrue(navigation.prepare(start, report))
        navigation.begin(tm, object())
        navigation.observe(target, {"frame": 5, "status": "on_road", "elapsed_s": 1.0})
        self.assertEqual(report["intent_api_error_count"], 1)
        self.assertEqual(report["navigation_finish"], "no_allowed_continuation")

    def test_reuse_roundtrip_rejects_profile_and_version_changes(self):
        profile={"xodr_sha256":"a","vehicle":"v","step":.05}
        doc=json.loads(json.dumps({"profile":profile,"profile_sha256":profile_key(profile),
                                   "rule_version":RULE_VERSION}))
        require_compatible(doc,profile)
        for key,value in (("xodr_sha256","b"),("vehicle","w"),("step",.06)):
            with self.subTest(key=key),self.assertRaises(ValueError):
                require_compatible(doc,profile|{key:value})
        with self.assertRaises(ValueError):
            require_compatible(doc|{"rule_version":RULE_VERSION+1},profile)
