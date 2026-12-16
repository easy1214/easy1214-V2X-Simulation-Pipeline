"""Fresh mobility and common-entry gates without a simulator or GPU."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
MODULE=importlib.util.spec_from_file_location("pipeline_entry_simulation",ROOT/"pipeline/run.py")
PIPELINE=importlib.util.module_from_spec(MODULE)
MODULE.loader.exec_module(PIPELINE)

from map_manifest import file_identity, write_manifest
from pipeline_contract import PhaseFailure
from pipeline_simulation import (acquisition_failure, compare_mobility, evaluate_recording, generated_replay,
                                 validate_live_options)


def config():
    return json.loads((ROOT/"configs/scenarios/june_a1_simulate.json").read_text())


def stream(path,rows):
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))


def frames():
    for index in range(1200):
        time=index*.05
        vehicles=[]
        for slot in (1,2):
            road=1 if index<600 else 2
            lane=dict(road_id=road,section_id=0,lane_id=-1,s=index*.3,width=3.5)
            vehicles.append(dict(vehicle_id=f"v{slot}",actor_id=30+slot,vehicle_model="vehicle.tesla.model3",
                                 frame=100+index,elapsed_s=time,position=[index*.3,slot*100.,.3],
                                 velocity=[6.,0.,0.],orientation_deg=[0.,0.,0.],speed_m_s=6.,
                                 control=dict(steer=0.,brake=0.,throttle=.2),valid=True,status="normal",
                                 exact_driving=lane,reference_waypoint=lane,lateral_offset_m=0.))
        yield dict(schema_version=2,world_id=6,frame=100+index,elapsed_s=time,simulation_time_s=20+time,
                   vehicles=vehicles,pairs=[dict(vehicle_ids=["v1","v2"],distance_3d_m=100.)])


class RecordingTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.cfg=config()
        self.rows=list(frames())
        self.cars={c["id"]:dict(seed=c["seed"],spawn=c["start"],spawn_lane="1:0:-1",
                    actor_id=30+i,collision_events=0) for i,c in enumerate(self.cfg["mobility"]["vehicles"],1)}
        path=self.root/"graph.json"
        identity=self.cfg["map"]["identity"]
        write_manifest(path,dict(source=dict(sha256=identity["xodr"]),edges={"1:0:-1>2:0:-1":{}}))
        self.spec=dict(config=self.cfg,identity=identity,inputs={"navigation_graph":file_identity(path)})
        self.paths={n:self.root/n for n in ("frames","collisions")}

    def evaluate(self, *, require_navigation=True, excluded=()):
        stream(self.paths["frames"],self.rows)
        stream(self.paths["collisions"],[])
        raw={n:file_identity(p) for n,p in self.paths.items()}
        diag=dict(vehicles=deepcopy(self.cars),status="completed",excluded=list(excluded))
        with patch("pipeline_simulation.replay_raw_refs",return_value=(self.paths,diag,deepcopy(diag))):
            return evaluate_recording(self.root,self.spec,raw,require_navigation=require_navigation)

    def test_records_are_requalified_from_frames_and_hash(self):
        report,new=self.evaluate()
        info=report["recording_validation"]
        self.assertTrue(info["passed"])
        self.assertTrue(info["directed_navigation_pass"])
        self.assertEqual(len(new),1200)
        self.assertEqual(info["frames_sha256"],file_identity(self.paths["frames"])["sha256"])

    def test_missing_frame_or_actor_is_a_mandatory_failure(self):
        missing=self.rows.pop(80)
        with self.assertRaises(PhaseFailure) as error:
            self.evaluate()
        self.assertEqual(error.exception.code,"invalid_poses")
        self.rows.insert(80,missing)
        self.rows[12]["vehicles"][1]["actor_id"]=77
        with self.assertRaises(PhaseFailure):
            self.evaluate()

    def test_observed_excluded_edge_cannot_pass(self):
        outcome,_=self.evaluate(excluded=["1:0:-1>2:0:-1"])
        self.assertFalse(outcome["recording_validation"]["passed"])
        self.assertIn("excluded_entry",outcome["evaluation"]["vehicles"]["v2"]["reasons"])

    def test_directional_navigation_gate_is_separate(self):
        for frame in self.rows:
            for car in frame["vehicles"]:
                car["exact_driving"]["road_id"]=1
        strict,_=self.evaluate()
        relaxed,_=self.evaluate(require_navigation=False)
        self.assertFalse(strict["recording_validation"]["passed"])
        self.assertTrue(relaxed["recording_validation"]["passed"])
        self.assertFalse(relaxed["recording_validation"]["directed_navigation_pass"])

    def test_generated_replay_binds_new_recording(self):
        self.evaluate()
        raw={name:file_identity(p) for name,p in self.paths.items()}
        old=self.cfg["mobility"]["recording_sha256"]
        result=generated_replay(self.cfg,raw,{"path":"new_report","sha256":"c"*64})
        self.assertEqual(result["mode"],"replay")
        self.assertNotEqual(result["mobility"]["recording_sha256"],old)
        self.assertEqual(result["replay"]["fresh_recording"]["reference_recording_sha256"],old)
        PIPELINE.validate_config(result)

    def test_compare_matches_serialized_and_in_memory_lane_sequences(self):
        report,rows=self.evaluate()
        evaluation=report["evaluation"]
        loaded=json.loads(json.dumps(evaluation))
        compared=compare_mobility(rows,rows,loaded,evaluation)
        self.assertTrue(compared["within_tolerance"])


class SimulateEntryTests(unittest.TestCase):
    def start(self,out):
        folder=out/"mobility"
        folder.mkdir()
        report=dict(startup_wall_s=2.,readback="byte_identical",xodr_sha256="b"*64,
                    map_ready_wall_s=3.,status="completed",profile=dict(carla_server="0.9.15"))
        write_manifest(folder/"diagnosis.json",report)
        write_manifest(folder/"supervisor.json",dict(exit_code=0,stop="runner_exited"))
        stream(folder/"frames.jsonl",frames())
        return {name:file_identity(folder/f) for name,f in (("diagnosis","diagnosis.json"),
                ("supervisor","supervisor.json"),("frames","frames.jsonl"))},{}

    def execute(self, *, acquire=None, verdict=None, geometry_exit=0):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=Path(tmp.name)
        path=root/"input.json"
        cfg=config()
        write_manifest(path,cfg)
        spec=dict(config=cfg,inputs={},adapter={},stations={})
        approval=verdict or dict(recording_validation={"passed":False},evaluation={},report={})
        probe=dict(software={},gpus=[{"free_mib":4096}],available_ram_kib=24*1024**2,disk_free_bytes=3*1024**3)
        responses=dict(exit_code=geometry_exit,code=None,detail=None,measurements={})
        observations=[({v["id"]:{} for v in cfg["mobility"]["vehicles"]},{}) for _ in range(1200)]
        def capture(_,out,*args,on_progress):
            raw,usage=(acquire or self.start)(out)
            diag=json.loads(Path(raw["diagnosis"]["path"]).read_text())
            on_progress({"startup_wall_s":diag["startup_wall_s"]})
            state=json.loads((out/"run_manifest.json").read_text())
            self.assertEqual(state["phases"]["map_load"]["status"],"running")
            on_progress(diag)
            state=json.loads((out/"run_manifest.json").read_text())
            self.assertEqual(state["phases"]["mobility"]["status"],"running")
            return raw,usage
        with (patch.object(PIPELINE,"preflight",return_value=spec),
              patch("pipeline_simulation.acquire", side_effect=capture),
              patch("pipeline_simulation.evaluate_recording",return_value=(approval,list(frames()))),
              patch("pipeline_simulation.compare_to_history",return_value={"within_tolerance":True}),
              patch("pipeline_simulation.bind_current"),
              patch.object(PIPELINE,"load_inputs",return_value=(None,None,None,None,list(frames()),observations)),
              patch.object(PIPELINE,"software_preflight",return_value=probe),
              patch.object(PIPELINE,"worker",return_value=responses) as worker):
            # Keep the shared coordinate phase's expected immutable references.
            spec["inputs"].update({key:{"path":"unused","sha256":"a"*64}
                                   for key in ("transform","wp4_validation","antenna_measurement")})
            code,out=PIPELINE.run(path,root/"runs")
        return code,out,json.loads((out/"run_manifest.json").read_text()),worker.call_args_list

    def test_simulate_blocks_channels_after_mobility_rejection(self):
        code,out,result,calls=self.execute()
        self.assertEqual(code,2)
        self.assertEqual(calls,[])
        self.assertTrue((out/"mobility/frames.jsonl").exists())
        self.assertEqual(result["phases"]["pose_validation"]["error"]["code"],"mobility_criteria_failed")
        self.assertEqual(result["phases"]["channels"]["blocked_by"],"pose_validation")

    def test_simulate_blocks_channels_on_invalid_antenna_geometry(self):
        code,_,result,calls=self.execute(geometry_exit=2,verdict=dict(recording_validation={"passed":True},
                                                                    evaluation={},report={}))
        self.assertEqual(code,2)
        self.assertEqual([x.args[0] for x in calls],["geometry"])
        self.assertEqual(result["phases"]["channels"]["blocked_by"],"antenna_geometry")

    def test_simulate_blocks_channels_on_frame_timeout(self):
        def stalls(folder):
            raw,usage=self.start(folder)
            p=Path(raw["supervisor"]["path"])
            write_manifest(p,dict(exit_code=1,stop="frame_progress_timeout"))
            raw["supervisor"]=file_identity(p)
            return raw,usage
        code,_,result,calls=self.execute(acquire=stalls)
        self.assertEqual(code,3)
        self.assertEqual(result["phases"]["mobility"]["error"]["code"],"frame_stall")
        self.assertFalse(calls)

    def test_unqualified_controls_rejected(self):
        cfg=config()
        cfg["simulation"]["recovery"]=True
        with self.assertRaises(PhaseFailure):
            validate_live_options(cfg)
        self.assertEqual(acquisition_failure({"stop":"trial_setup_timeout"},{}),"carla_startup_timeout")
        self.assertEqual(acquisition_failure({"stop":"memory_limit"},{}),"resource_limit")

    def test_worker_cannot_fall_back_to_archived_poses(self):
        from pipeline_replay_worker import pose_inputs

        with self.assertRaisesRegex(ValueError,"current mobility verdict"):
            pose_inputs({"config":{"mode":"simulate"}})
        with self.assertRaisesRegex(ValueError,"differs from the accepted"):
            pose_inputs({"config":{"mode":"simulate"},"current_recording":{"frames":"fresh","report":"verdict"},
                         "adapter":{"artifacts":{"frames":"historical","report":"verdict"}}})


if __name__=="__main__":
    unittest.main()
