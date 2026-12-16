"""Offline gate regressions. Historical local outputs are not needed."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from assess_map_suitability import assess, build_inventory, coordinate_assessment, static_assessment
from experimental_map_validation import profile_key
from map_manifest import file_identity
from pipeline_contract import new_manifest, record_phase, scenario_config, validate_config
from suitability_evidence import fleet_record, verified


IDENTITY={"osm":"a"*64,"xodr":"b"*64,"scene":"c"*64}


def mobility(count):
    return dict(configuration_id=f"example-{count}",profile_sha256="b"*64,navigation_sha256="c"*64,
                recording_sha256="d"*64,seconds=60,rate_hz=20,tm_seed=7,navigation_mode="seeded",
                vehicles=[dict(id=f"v{i}",model="vehicle.example",seed=i,start=[i,-1,20.])
                          for i in range(count)])


def radio(cars):
    return dict(kind="v2i",rate_hz=5,frequency_hz=5.9e9,links=[[c["id"],"rsu"] for c in cars],
                antenna={"pattern":"iso"}, vehicle_antennas_m={c["id"]:[0,0,1.5] for c in cars},
                rsu=dict(id="rsu",height_m=6,strategy="sampled",artifact_sha256="e"*64),
                fspl_model="free_space_3d",solver={"samples_per_src":4096})


def evidence(m=None, rf=None, outcome="mobility_validated", static="statically_suitable"):
    return dict(identity=IDENTITY,static=dict(status=static),coordinates=dict(status="validated"),
                cases=[] if m is None else [dict(mobility=m,vehicle_count=len(m["vehicles"]),radio=rf,
                         outcome=outcome,full_pose_record=True,navigation_pass=False,
                         geometry_accepted=rf is not None,
                         reproducibility="frame_exact",technical_cause="frame_watchdog")])


def config(count,mode="replay",rf=True):
    m=mobility(count)
    return scenario_config(mode=mode,vehicle_count=count,osm_input="map.osm",identity=IDENTITY,
                           mobility=m,radio=radio(m["vehicles"]) if rf else None)


class EligibilityTests(unittest.TestCase):
    def test_static_readiness_compares_raw_topology_and_rejects_live_only_edges(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            osm=root/"map.osm"
            osm.write_text('<osm version="0.6"><bounds minlat="1" minlon="1" maxlat="2" maxlon="2"/>'
                           '<node id="3" lat="1.5" lon="1.5"/><way id="4"><nd ref="3"/></way></osm>')
            xodr=root/"map.xodr"
            xodr.write_text('<OpenDRIVE><road><lanes><laneSection><right><lane type="driving"/>'
                            '</right></laneSection></lanes></road></OpenDRIVE>')
            ref={key:{"sha256":digest} for key,digest in IDENTITY.items()}
            files=dict(osm=osm,xodr=xodr,scene=root/"scene.xml",manifest="manifest",graph="graph",
                       carla="carla",scene_load="scene_load")
            reports={"manifest":{"osm":{"archive":ref["osm"]},"shoulders":{"enabled":False},
                         "opendrive":ref["xodr"],"carla_load":{"status":"confirmed","parameters":{},
                         "selected":ref["xodr"],"submitted":ref["xodr"]},
                         "sionna_scene":{"status":"generated",**ref["scene"]},"map_generation":{"status":"completed"}},
                     "graph":{"identity":{key+"_sha256":value for key,value in IDENTITY.items()},
                         "inventory":{"raw_driving_topology":2,"lanes":["a","b"],
                         "edges":{"a>b":{"geometric_features":[]}},
                         "assessment":{"candidates":{"a":{"eligible":True,"reachable_sections":2}}}}},
                     "carla":{"live_edges":2,"offline_edges":2,"live_only":[],"offline_only":[],"version":"test",
                              "live":{"waypoints_5m":2},"ray_counts":{"hit":1}},
                     "scene_load":{"status":"loaded"}}
            with (patch("assess_map_suitability.document",side_effect=reports.__getitem__),
                  patch("assess_map_suitability.scene_identity",return_value=ref["scene"])):
                self.assertEqual(static_assessment(files,ref,IDENTITY,"modern")["status"],"statically_suitable")
                reports["carla"]["live_only"]=["foreign edge"]
                self.assertFalse(static_assessment(files,ref,IDENTITY,"modern")["checks"]["carla_initialization"])

    def test_exact_recorded_radio_is_qualified_for_replay_only(self):
        for count in (1,2,4,8):
            with self.subTest(count=count):
                c=config(count)
                e=evidence(c["mobility"],c["radio"])
                result=assess(c,e)
                self.assertEqual(result["v2x"],"v2x_validated")
                self.assertTrue(result["admission"]["qualified_v2x_result"])
                active=assess(dict(c,mode="simulate"),e)
                self.assertTrue(active["admission"]["live_reference_candidate"])
                self.assertFalse(active["admission"]["qualified_v2x_result"])

    def test_static_only_and_wrong_count_never_admit_mobility(self):
        c=config(8)
        m=config(4)["mobility"]
        for e in (evidence(),evidence(m),evidence(dict(m,configuration_id=c["mobility"]["configuration_id"]))):
            result=assess(c,e)
            self.assertEqual(result["static"],"statically_suitable")
            self.assertEqual(result["mobility"],"missing_or_incompatible_evidence")
            self.assertFalse(result["admission"]["qualified_v2x_result"])

    def test_partial_technical_and_criteria_failures_remain_distinct(self):
        c=config(1)
        for state in ("experimentally_limited","technical_error","criteria_not_met"):
            result=assess(c,evidence(c["mobility"],c["radio"],state))
            self.assertEqual(result["mobility"],state)
            self.assertFalse(result["admission"]["recorded_channel_experiment"])
            self.assertEqual(bool(result["technical_errors"]),state=="technical_error")

    def test_seeds_starts_models_nav_policy_and_recording_are_bound(self):
        c=config(4)
        e=evidence(c["mobility"],c["radio"])
        updates=[("seed",96),("start",[9,-1,4.]),("model","changed")]
        for key,value in updates:
            alt=deepcopy(c)
            alt["mobility"]["vehicles"][0][key]=value
            self.assertIn("mobility_profile_seed_start_or_recording",assess(alt,e)["incompatible"])
        for key in ("profile_sha256","navigation_sha256","recording_sha256"):
            alt=deepcopy(c)
            alt["mobility"][key]="9"*64
            self.assertIn("mobility_profile_seed_start_or_recording",assess(alt,e)["incompatible"])

    def test_frequency_or_solver_change_preserves_mobility_but_requires_channel_test(self):
        c=config(4)
        original=evidence(c["mobility"],c["radio"])
        variant=deepcopy(c)
        variant["radio"]["solver"]["samples_per_src"]=8192
        variant["radio"]["frequency_hz"]=6e9
        result=assess(variant,original)
        self.assertEqual(result["mobility"],"mobility_validated")
        self.assertTrue(result["admission"]["recorded_channel_experiment"])
        self.assertFalse(result["admission"]["qualified_v2x_result"])
        variant["radio"]["rsu"]["height_m"]=8
        self.assertFalse(assess(variant,original)["admission"]["recorded_channel_experiment"])

    def test_incomplete_pose_check_blocks_positive_fleet_label(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)
            p=out/"frames.jsonl"
            r=out/"report.json"
            profile=dict(xodr_sha256=IDENTITY["xodr"],step_s=.05)
            cars={f"v{i}":dict(actor_id=i) for i in (0,1)}
            r.write_text(json.dumps(dict(report=dict(xodr_sha256=IDENTITY["xodr"],scenario={"id":"two"},
                profile=profile,profile_sha256=profile_key(profile),vehicles=cars),
                evaluation=dict(common_frames=1200,mobility_pass=True))))
            with p.open("w") as stream:
                for i in range(1200):
                    frame=dict(frame=100+i,world_id=2,elapsed_s=.05*i,simulation_time_s=10+.05*i,
                        schema_version=2,vehicles=[dict(vehicle_id=k,actor_id=j,frame=100+i,elapsed_s=.05*i,
                                  position=[j,0,0],orientation_deg=[0,0,0],valid=i!=4)
                                                   for j,k in enumerate(cars)],
                        pairs=[dict(vehicle_ids=list(cars),distance_3d_m=1.)])
                    stream.write(json.dumps(frame)+"\n")
            with self.assertRaisesRegex(ValueError,"invalid fleet data"):
                fleet_record({"frames":file_identity(p)},dict(report=r,frames=p),IDENTITY,"two")

    def test_cross_map_and_missing_coordinates_block_admission(self):
        c=config(2)
        ee=evidence(c["mobility"],c["radio"])
        ee["identity"]={**IDENTITY,"xodr":"1"*64}
        self.assertEqual(assess(c,ee)["static"],"missing_or_incompatible_evidence")
        ee=evidence(c["mobility"],c["radio"])
        ee["coordinates"]={"status":"candidate_only"}
        result=assess(c,ee)
        self.assertIn("accepted_coordinates_and_antenna",result["missing"])
        self.assertFalse(result["admission"]["qualified_v2x_result"])
        ee=evidence(c["mobility"],c["radio"])
        ee["cases"][0]["full_pose_record"]=False
        self.assertIn("complete_valid_poses",assess(c,ee)["not_met"])
        ee["cases"][0].update(full_pose_record=True,geometry_accepted=False)
        self.assertIn("recording_specific_geometry_and_channel_baseline",assess(c,ee)["missing"])

    def test_catalog_missing_artifact_and_coordinate_digest_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            reference={"path":"transform.json","sha256":"0"*64}
            catalog=dict(schema_version=1,map_name="fixture",identity=IDENTITY,
                         files={"transform":reference},static_files=["transform"])
            missing=build_inventory(p,catalog)
            self.assertEqual(missing["issues"][0]["kind"],"missing")
            (p/"transform.json").write_text(json.dumps(dict(identities=dict(IDENTITY,scene="0"*64))))
            with self.assertRaisesRegex(ValueError,"Hash mismatch"):
                verified(p,reference)
            incompatible=build_inventory(p,catalog)
            self.assertEqual(incompatible["issues"][0]["kind"],"incompatible")
            with self.assertRaisesRegex(ValueError,"another map"):
                coordinate_assessment({"transform":p/"transform.json"},{},IDENTITY)

    def test_validate_accepts_new_map_but_replay_requires_its_identity(self):
        c=scenario_config(mode="validate",vehicle_count=4,osm_input="new.osm",identity=None)
        self.assertIsNone(c["map"]["identity"])
        self.assertEqual(assess(c,evidence())["static"],"not_investigated")
        with self.assertRaises(ValueError):
            validate_config(dict(c,mode="replay"))
        v=config(4)
        v["radio"]["links"].append(["bad-vehicle","rsu"])
        with self.assertRaises(ValueError):
            validate_config(v)

    def test_manifest_persists_partial_outputs_and_blocks_dependent_phases(self):
        c=config(4)
        m=new_manifest(c,{"carla":"test"})
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"run.json"
            with self.assertRaises(ValueError):
                record_phase(p,m,"channels","passed")
            record_phase(p,m,"eligibility","passed",validation={"source":"pinned"})
            record_phase(p,m,"recording","passed",artifacts={"frames":"pinned recording"})
            record_phase(p,m,"pose_validation","failed",error_code="invalid_poses",detail="non-finite")
            result=json.loads(p.read_text())
        self.assertEqual(result["status"],"stopped")
        self.assertEqual(result["phases"]["pose_validation"]["error"]["kind"],"criteria_not_met")
        self.assertEqual(result["phases"]["channels"]["status"],"blocked")
        self.assertEqual(result["outputs"]["recording"]["frames"],"pinned recording")
        self.assertIsNotNone(result["finished_at"])

    def test_hang_failure_is_technical_not_bad_mobility_evidence(self):
        c=config(4,mode="simulate",rf=False)
        m=new_manifest(c,{})
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"run.json"
            record_phase(p,m,"eligibility","passed")
            record_phase(p,m,"carla_init","passed")
            record_phase(p,m,"map_load","passed")
            record_phase(p,m,"mobility","running",artifacts={"frames":"partial recording"})
            record_phase(p,m,"mobility","failed",error_code="frame_stall")
        self.assertEqual(m["phases"]["mobility"]["error"]["kind"],"technical_error")
        self.assertEqual(m["phases"]["pose_validation"]["status"],"blocked")
        self.assertEqual(m["phases"]["mobility"]["artifacts"]["frames"],"partial recording")


if __name__=="__main__":
    unittest.main()
