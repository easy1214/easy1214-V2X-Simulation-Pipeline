"""Optional output binding and encoding checks, without starting CARLA or Blender."""

from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
MODULE=importlib.util.spec_from_file_location("pipeline_entry_outputs",ROOT/"pipeline/run.py")
PIPELINE=importlib.util.module_from_spec(MODULE)
MODULE.loader.exec_module(PIPELINE)

from check_replay_video import check_video
from map_manifest import file_identity,write_manifest
from pipeline_simulation import validate_live_options
from pipeline_video import check_capture,encode,encoder_inputs
from radio_map_grid import reference_grid
from render_replay_overlays import label_positions
from video_replay import Camera,index_overlay,indicator_anchor


class VideoBindingTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.camera=Camera(1920,1080,62.)
        self.station={"antenna_carla_road_equivalent":[50.,-5.,6.]}
        self.config={"camera":vars(self.camera),"sources":{"motion":{"sha256":"a"*64}}}
        self.cars=[dict(vehicle_id="v1",actor_id=1,position=[50.,0.,0.],orientation_deg=[0.,0.,0.]),
                   dict(vehicle_id="v2",actor_id=2,position=[50.,10.,0.],orientation_deg=[0.,0.,0.])]
        self.frames=[dict(frame=100+i,world_id=51,elapsed_s=i*.05,simulation_time_s=20+i*.05,
                          vehicles=self.cars) for i in range(2)]
        self.loaded=(None,{"xodr":"b"*64},None,self.frames,{"generation_parameters":{"a":1}},
                     {"vehicle_ids":["v1","v2"],"stations":{"rsu1":self.station}},None)
        self.meta=dict(complete=True,camera_spec=vars(self.camera),input_sources=self.config["sources"],
                       xodr_sha256="b"*64,rsu=self.station,generation={"a":1},scope="visual_pose_replay",
                       vehicles={car["vehicle_id"]:dict(center=[0,0,0],extent=[1,1,1],
                                 replay_actor_id=20+i,source_actor_id=car["actor_id"])
                                 for i,car in enumerate(self.cars)})
        (self.root/"rgb").mkdir()
        self.records=[]
        matrix=np.eye(4)
        rsu,_=self.camera.project(self.station["antenna_carla_road_equivalent"],matrix)
        for i,frame in enumerate(self.frames):
            image=f"rgb/{i:06d}.png"
            png=self.root/image
            Image.new("RGB",(2,2)).save(png)
            record=dict(image_index=i,source_frame=frame["frame"],source_world_id=51,
                        source_time_s=frame["elapsed_s"],source_simulation_time_s=frame["simulation_time_s"],
                        sensor_frame=10+i,replay_frame=10+i,sensor_time_s=i*.05,replay_time_s=i*.05,
                        sensor_width=1920,sensor_height=1080,sensor_fov_deg=62.,world_to_camera=matrix.tolist(),
                        rsu_px=rsu.tolist(),image=image,sha256=file_identity(png)["sha256"],vehicles={})
            for car in self.cars:
                key=car["vehicle_id"]
                box=self.meta["vehicles"][key]
                anchor=np.asarray(car["position"])+indicator_anchor(box["center"],box["extent"])
                xy,_=self.camera.project(anchor,matrix)
                record["vehicles"][key]=dict(replay_actor_id=box["replay_actor_id"],actual_position_m=car["position"],
                                              actual_angles_deg=car["orientation_deg"],anchor_px=xy.tolist())
            self.records.append(record)

    def verify(self):
        self.meta["base_sequence_sha256"]=hashlib.sha256("".join(r["sha256"] for r in self.records).encode()).hexdigest()
        write_manifest(self.root/"capture.json",self.meta)
        (self.root/"rgb_index.jsonl").write_text("".join(json.dumps(r)+"\n" for r in self.records))
        return check_capture(self.root,self.config,self.loaded)

    def test_validate_one_source_camera_frame_and_pose_grid(self):
        self.assertEqual(len(self.verify()[0]),2)
        original=deepcopy(self.records)
        for key,value in (("sensor_frame",10),("source_world_id",52),("sensor_fov_deg",64)):
            self.records=deepcopy(original)
            self.records[1][key]=value
            with self.assertRaises(ValueError):
                self.verify()
        self.records=original[:-1]
        with self.assertRaises(ValueError):
            self.verify()

    def test_capture_cannot_be_reused_after_source_or_camera_change(self):
        self.verify()
        self.config["sources"]={"motion":{"sha256":"c"*64}}
        with self.assertRaises(ValueError):
            self.verify()
        self.config["sources"]=self.meta["input_sources"]
        self.config["camera"]={**self.config["camera"],"fov":75}
        with self.assertRaises(ValueError):
            self.verify()

    def test_eight_labels_have_non_overlapping_alternatives(self):
        points={f"v{i}":(1400+i*4,190+i*3) for i in range(1,9)}
        rects=label_positions(points,(1400.,220.),(1920,1080))
        self.assertEqual(len(rects),8)
        from render_replay_overlays import intersects
        from itertools import combinations
        self.assertFalse(any(intersects(a,b) for a,b in combinations(rects.values(),2)))

    def test_generalized_overlay_needs_every_frame_and_model(self):
        rows=[dict(frame=f["frame"],vehicle_id=k,model=m,rsu_id="rsu1",link_id=f"{k}->rsu1",
                   scenario_id="E1",world_id=51,elapsed_s=f["elapsed_s"])
              for f in self.frames for k in ("v1","v2") for m in ("fspl","sionna_rt")]
        self.assertEqual(len(index_overlay(rows,self.frames,["v1","v2"],"rsu1","E1")),8)
        with self.assertRaises(ValueError):
            index_overlay(rows[:-1],self.frames,["v1","v2"],"rsu1","E1")


class OutputExecutionTests(unittest.TestCase):
    def test_encoder_rejects_replaced_rgb_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            video=Path(tmp)
            (video/"capture").mkdir()
            (video/"overlays").mkdir()
            raw=video/"capture/frame.png"
            raw.write_bytes(b"first image")
            digest=file_identity(raw)["sha256"]
            record=dict(image="frame.png",image_index=0,source_frame=123,sha256=digest)
            row=dict(source_frame=123,base_sha256=digest,image_index=0)
            write_manifest(video/"overlays/overlays.json",dict(base_sequence_sha256="seq",images_per_model=1))
            (video/"overlays/overlay_index.jsonl").write_text(json.dumps(row)+"\n")
            raw.write_bytes(b"replaced image")
            with patch("pipeline_video.check_capture",return_value=([record],"seq")):
                with self.assertRaisesRegex(ValueError,"RGB image changed"):
                    encoder_inputs(video,{},(None,None,None,[{}]))

    def test_encoder_keeps_pair_depth_and_checks_media(self):
        with tempfile.TemporaryDirectory() as tmp:
            video=Path(tmp)
            config={"camera":{"width":1920,"height":1080}}
            records=[{},{}]
            specs=[]
            def fake_blender(command,path,*args):
                self.assertEqual(command,"encode")
                path.write_bytes(b"fixture")
                specs.append((path.stem,args))
            with (patch("pipeline_video.encoder_inputs",return_value=(records,None,"abc",{"resolution":[1300,900]})),
                  patch("pipeline_video.blender",side_effect=fake_blender),
                  patch("pipeline_video.check_video",return_value={"codec":"avc1"}) as verify):
                encode(video,config,None)
            sizes=[tuple(c.args[1:]) for c in verify.call_args_list]
            self.assertEqual(sizes,[(1920,1080,2),(1920,1080,2),(3840,1080,2),(1300,900,2)])
            self.assertEqual(len(specs[2][1]),7)
            self.assertEqual(json.loads((video/"encoding.json").read_text())["vergleich"]["base_sequence"],"abc")

    def test_video_frame_timing_is_mandatory(self):
        bad=dict(width=1920,height=1080,codec="avc1",frames=1199,fps=20.,duration_s=59.95,
                 constant_frame_spacing=True)
        with patch("check_replay_video.inspect_video",return_value=bad):
            with self.assertRaises(ValueError):
                check_video(Path("discard.mp4"),1920,1080,1200)

    def test_full_configuration_keeps_frozen_mobility_inputs(self):
        full=json.loads((ROOT/"configs/scenarios/june_e1_full.json").read_text())
        vanilla=json.loads((ROOT/"configs/scenarios/june_e1_simulate.json").read_text())
        validate_live_options(full)
        validate_live_options(vanilla)
        for key in ("map","mobility","radio","simulation"):
            self.assertEqual(full[key],vanilla[key])
        self.assertTrue(full["outputs"]["video"]["enabled"])
        self.assertFalse(full["outputs"]["radio_map"]["enabled"])
        full["outputs"]["radio_map"]["enabled"]=True
        full["outputs"]["radio_map"]["require_wp10_reference"]=False
        with self.assertRaises(PIPELINE.PhaseFailure):
            validate_live_options(full)

    def test_incompatible_reference_grid_is_rejected(self):
        baseline=dict(bounds=[-330,395,-455,830],cell_m=5.,height_m=2.)
        options=dict(cell_m=5.,receiver_height_m=1.7,require_wp10_reference=True)
        grid,expected=reference_grid(options,baseline,.30000001192)
        self.assertEqual(grid,expected)
        self.assertEqual(grid.shape,(257,145))
        with self.assertRaisesRegex(ValueError,"WP10 raster"):
            reference_grid(dict(options,cell_m=2.5),baseline,.3)

    def test_optional_error_is_recorded_without_touching_channel_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"logs").mkdir()
            channel=root/"channel.csv"
            channel.write_text("verified channel rows")
            ref=file_identity(channel,root)
            manifest={"phases":{"channels":{"status":"passed","artifacts":{"channel":ref}},
                                "video":{"status":"running"}}}
            result=dict(code="resource_limit",detail="memory guard",exit_code=-15,measurements={"rss":123})
            with patch.object(PIPELINE,"worker",return_value=result):
                with self.assertRaises(PIPELINE.PhaseFailure):
                    PIPELINE.output_step(root,manifest,"video","video_capture",None,float("inf"),{})
            saved=json.loads((root/"run_manifest.json").read_text())
            self.assertEqual(saved["phases"]["video"]["subphases"]["video_capture"]["status"],"failed")
            self.assertEqual(saved["phases"]["channels"]["artifacts"]["channel"],file_identity(channel,root))

    def test_recovery_reuses_good_products_and_preserves_partial_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"analysis").mkdir()
            (root/"video/capture").mkdir(parents=True)
            partial=root/"video/capture/carla.log"
            partial.write_text("incomplete startup")
            configuration=json.loads((ROOT/"configs/scenarios/june_e1_full.json").read_text())
            write_manifest(root/"configuration.json",configuration)
            write_manifest(root/"resolved.json",{"adapter":{}})
            manifest=dict(mode="simulate",status="completed_with_warnings",outputs={},
                          recording={"frames":{"sha256":"a"*64}},
                          phases={"video":{"status":"optional_failed","subphases":{"video_capture":{"status":"failed"}}},
                                  "radio_map":{"status":"passed"}})
            write_manifest(root/"run_manifest.json",manifest)
            def finish(out,result,config,*args,**kwargs):
                self.assertTrue(kwargs["resume"])
                self.assertFalse(partial.exists())
                self.assertEqual(config["outputs"]["video"]["capture_max_rss_gib"],16)
                self.assertEqual(result["phases"]["radio_map"]["status"],"passed")
            with (patch.object(PIPELINE,"load_inputs",return_value=(None,None,None,None,[],None)),
                  patch.object(PIPELINE,"verify_complete_output",return_value={"passed":True}),
                  patch.object(PIPELINE,"integrated_video",side_effect=finish)):
                self.assertEqual(PIPELINE.resume_video(root,16),0)
            self.assertEqual(next(root.glob("video_attempt_*/video/capture/carla.log")).read_text(),
                             "incomplete startup")


if __name__=="__main__":
    unittest.main()
