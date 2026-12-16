"""WP9 capture, overlays and H.264 outputs bound to a passed pipeline recording."""

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from channel_metrics import free_space_pathloss_db
from check_replay_video import check_video
from communication_scenario import DirectedLink
from link_visualization import Palette, build_states
from map_manifest import file_identity, write_manifest
from mobility_replay import require_file_hashes, sample_indices
from render_replay_overlays import MODELS, read_capture, render_overlays
from replay_inputs import load_inputs, read_json
from replay_statistics import checked_index, read_csv
from run_link_visualization import load_geometry
from video_replay import Camera, index_overlay, validated_overlay, world_points, indicator_anchor

BLENDER=ROOT/"tools/blender_versions/blender-4.2.22-linux-x64/blender"


def load_bundle(video):
    config=read_json(video/"inputs.json")
    files=require_file_hashes(config["sources"],file_identity)
    spec=read_json(files["resolved"])
    inputs,ids,meta,transform,frames,observations=load_inputs(spec["adapter"])
    current=spec.get("current_recording")
    if (not current or spec["adapter"]["artifacts"]["frames"]!=current["frames"]
            or config["sources"]["motion"]!=current["frames"]):
        raise ValueError("RGB products require the accepted fresh recording")
    radio=spec["radio"]
    proof=read_json(files["channel_validation"])
    if not proof["passed"] or proof["frames_sha256"]!=current["frames"]["sha256"]:
        raise ValueError("The current recording lacks channel validation")
    if ids!=spec["identity"] or radio["kind"]!="v2i" or len(spec["stations"])!=1:
        raise ValueError("Expected the bound vehicle-to-RSU scenario")
    scenario=spec["config"]["mobility"]["configuration_id"]
    vehicles=list(spec["adapter"]["recording"]["seeds"])
    station=next(iter(spec["stations"]))
    if set(map(tuple,radio["links"]))!={(v,station) for v in vehicles}:
        raise ValueError("One link to the RSU is required for every indicated vehicle")
    viz=read_json(files["visualization_summary"])
    palette=Palette(*spec["config"]["outputs"]["visualization"]["thresholds_db"])
    wp8=dict(identities=ids,scenario_id=scenario,stations=spec["stations"],vehicle_ids=vehicles,
             palette=viz["palette"],frequency_hz=radio["frequency_hz"],channel_rate_hz=radio["rate_hz"])
    if Palette(**wp8["palette"])!=palette:
        raise ValueError("The display palette differs from the accepted configuration")
    with files["states"].open() as stream:
        states=index_overlay(csv.DictReader(stream),frames,vehicles,station,scenario)
    recorded=read_json(inputs["report"])["report"]
    validated_overlay(states,frames,observations,recorded,wp8)

    # Reconstruct the verified WP8 sample-and-hold table from the accepted point channels.
    rows=read_csv(files["channels"])
    grid=[frames[i] for i in sample_indices(len(frames),radio["rate_hz"])]
    checked_index(rows,grid,radio["links"],frequency_hz=radio["frequency_hz"],fspl=free_space_pathloss_db)
    for row in rows:
        for key in ("frame","world_id"):
            row[key]=int(row[key])
        for key in ("elapsed_s","simulation_time_s"):
            row[key]=float(row[key])
    poses=load_geometry(files["geometry"],frames,observations,vehicles,transform,meta)
    links=[DirectedLink(*p) for p in radio["links"]]
    for expected in build_states(scenario,frames,poses,spec["stations"],links,rows,radio["rate_hz"],palette):
        key=expected["frame"],expected["vehicle_id"],expected["model"]
        actual=states[key]
        for field in ("status","pathloss_db","color_class","color_hex","timing","source_channel_frame",
                      "expected_channel_frame","age_s","age_frames","geometry_status"):
            value=expected[field]
            if actual[field]!=("" if value is None else str(value)):
                raise ValueError(f"Display state or sample lifetime changed at {key}: {field}")
    return config,(inputs,ids,transform,frames,recorded["profile"],wp8,states)


def check_capture(folder,config,loaded):
    from video_replay import check_actors

    _,ids,_,frames,profile,wp8,_=loaded
    meta=read_json(folder/"capture.json")
    records,sequence=read_capture(folder,[f["frame"] for f in frames])
    if (meta["camera_spec"]!=config["camera"] or meta["input_sources"]!=config["sources"]
            or meta["xodr_sha256"]!=ids["xodr"] or meta["rsu"]!=next(iter(wp8["stations"].values()))
            or meta["generation"]!=profile["generation_parameters"] or meta["scope"]!="visual_pose_replay"):
        raise ValueError("RGB archive has incompatible camera, recording sources or scene")
    camera=Camera(**config["camera"])
    reference=records[0]["world_to_camera"]
    actors={k:v["replay_actor_id"] for k,v in meta["vehicles"].items()}
    check_actors(actors,wp8["vehicle_ids"])
    for row,frame in zip(records,frames,strict=True):
        if (row["source_world_id"]!=frame["world_id"] or row["source_time_s"]!=frame["elapsed_s"]
                or row["source_simulation_time_s"]!=frame["simulation_time_s"]
                or abs(row["sensor_time_s"]-row["replay_time_s"])>1e-4
                or (row["sensor_width"],row["sensor_height"],row["sensor_fov_deg"])!=(camera.width,camera.height,camera.fov)
                or not np.allclose(row["world_to_camera"],reference,atol=1e-7,rtol=0)
                or set(row["vehicles"])!=set(actors)):
            raise ValueError(f"RGB clock, vehicle or camera binding differs at {row['source_frame']}")
        for goal in frame["vehicles"]:
            vehicle=goal["vehicle_id"]
            saved=row["vehicles"][vehicle]
            box=meta["vehicles"][vehicle]
            p,r=saved["actual_position_m"],saved["actual_angles_deg"]
            angle=max(abs(math.remainder(a-b,360.)) for a,b in zip(r,goal["orientation_deg"],strict=True))
            if (box["source_actor_id"]!=goal["actor_id"] or saved["replay_actor_id"]!=actors[vehicle]
                    or math.dist(p,goal["position"])>.025 or angle>.1):
                raise ValueError(f"RGB pose differs: {row['source_frame']} {vehicle}")
            anchor=world_points(p,r,indicator_anchor(box["center"],box["extent"]))
            projected,visible=camera.project(anchor,row["world_to_camera"])
            if not visible or not np.allclose(projected,saved["anchor_px"],atol=1e-6,rtol=0):
                raise ValueError("Vehicle indicator projection differs")
        xy,visible=camera.project(meta["rsu"]["antenna_carla_road_equivalent"],row["world_to_camera"])
        if not visible or not np.allclose(xy,row["rsu_px"],atol=1e-6,rtol=0):
            raise ValueError("Station indicator projection differs")
    return records,sequence


def capture(video,config,loaded):
    from capture_visual_replay import launch
    from validate_pipeline import carla_slot

    args=SimpleNamespace(output=video/"capture",carla_dir=ROOT/"carla",port=2000,full=True,managed=True,
                         startup_timeout=config["startup_timeout_s"])
    with carla_slot():
        launch(args,config,loaded,None)


def sample_cases(config,frames):
    path=Path(config["sources"]["cases"]["path"])
    chosen={name:int(pair["sionna_rt"]["frame"]) for name,pair in read_json(path).items()}
    chosen.update(first=frames[0]["frame"],last=frames[-1]["frame"])
    numbers={f["frame"]:i for i,f in enumerate(frames)}
    return {reason:numbers[frame] for reason,frame in chosen.items()}


def overlays(video,config,loaded):
    records,sequence=check_capture(video/"capture",config,loaded)
    frames=loaded[3]
    samples=sample_cases(config,frames)
    focus={frames[i]["frame"] for i in samples.values()}
    render_overlays(video/"capture",video/"overlays",records,sequence,loaded[-2],loaded[-1],focus)
    write_manifest(video/"samples.json",samples)


def map_frames(video,config,loaded):
    from render_replay_map import render_map_sequence

    paths,_,transform,frames,_,metadata,states=loaded
    start=time.monotonic()
    size=render_map_sequence(video/"map_frames",paths["scene"],transform,frames,metadata,states)
    sequence=[file_identity(video/"map_frames"/f"{i:06d}.png",video) for i in range(len(frames))]
    write_manifest(video/"map_frames.json",dict(frames=len(frames),resolution=size,sequence=sequence,
                                               frame_ids=[f["frame"] for f in frames],
                                               seconds=time.monotonic()-start))


def blender(*arguments):
    command=[BLENDER,"-b","-t","4","-noaudio","--factory-startup","--python-exit-code","1",
             "--python",ROOT/"sionna/encode_replay_video.py","--",*map(str,arguments)]
    subprocess.run(command,check=True,cwd=ROOT)


def encoder_inputs(video,config,loaded):
    """Check all display images and their pairing before Blender reads them."""
    frames=loaded[3]
    overlays=read_json(video/"overlays/overlays.json")
    capture_dir=video/"capture"
    records,sequence=check_capture(capture_dir,config,loaded)
    with (video/"overlays/overlay_index.jsonl").open() as stream:
        paired=list(map(json.loads,stream))
    if (len(paired)!=len(records) or overlays["base_sequence_sha256"]!=sequence
            or overlays["images_per_model"]!=len(records)):
        raise ValueError("Overlay inventory differs from the verified RGB sequence")
    for row,record in zip(paired,records,strict=True):
        if (row["source_frame"],row["base_sha256"],row["image_index"])!=(
                record["source_frame"],record["sha256"],record["image_index"]):
            raise ValueError("Overlay index is shifted or uses a different RGB capture")
        raw=capture_dir/record["image"]
        if file_identity(raw,capture_dir)["sha256"]!=record["sha256"]:
            raise ValueError(f"RGB image changed after overlay rendering: {raw}")
        for model in MODELS:
            filename=video/"overlays"/model/f"{record['image_index']:06d}.png"
            if file_identity(filename,video/"overlays")!=row["outputs"][model]:
                raise ValueError(f"Overlay pixels changed for {filename}")
    maps=read_json(video/"map_frames.json")
    if maps["frame_ids"]!=[f["frame"] for f in frames] or len(maps["sequence"])!=len(frames):
        raise ValueError("Map sequence does not span the current frames")
    for i,ref in enumerate(maps["sequence"]):
        if file_identity(video/"map_frames"/f"{i:06d}.png",video)!=ref:
            raise ValueError("Map image changed before encoding")
    return records,paired,sequence,maps


def movies(video,config,maps):
    w,h=(config["camera"][field] for field in ("width","height"))
    a,b=(video/"overlays"/model for model in MODELS)
    return {
        "fspl":((w,h),(a,)),
        "sionna":((w,h),(b,)),
        "vergleich":((w,h),(a,b)),
        "kartenvergleich":(tuple(maps["resolution"]),(video/"map_frames",)),
    }


def encode(video,config,loaded):
    records,_,sequence,maps=encoder_inputs(video,config,loaded)
    output=video/"mp4"
    output.mkdir(exist_ok=True)
    metadata={}
    for name,(size,folders) in movies(video,config,maps).items():
        started=time.monotonic()
        path=output/f"{name}.mp4"
        if path.exists():
            raise ValueError(f"Existing video at {path}, refusing to replace it")
        blender("encode",path,*folders,"--size",*size,"--count",len(records))
        dims=(size[0]*len(folders),size[1])
        entry=check_video(path,*dims,len(records))
        metadata[name]=dict(entry,artifact=file_identity(path,video),size_bytes=path.stat().st_size,
                            seconds=time.monotonic()-started,encoder="Blender FFmpeg / H.264",
                            base_sequence=sequence if name!="kartenvergleich" else None)
        write_manifest(video/"encoding.json",metadata)


def image_difference(actual,expected):
    a,b=np.asarray(actual,dtype=np.int16),np.asarray(expected,dtype=np.int16)
    return float(np.mean(np.abs(a-b)))


def pixel_marker(image,rect,expected,offset):
    x,y,*_=rect
    x+=offset+19
    y+=20
    patch=np.asarray(image.crop((int(x)-2,int(y)-2,int(x)+3,int(y)+3)),dtype=float)
    return float(np.max(np.abs(np.median(patch,axis=(0,1))-expected)))


def validate_videos(video,config,loaded):
    records,paired,sequence,maps=encoder_inputs(video,config,loaded)
    metadata=read_json(video/"encoding.json")
    cases=read_json(video/"samples.json")
    indices=sorted(set(cases.values()))
    evidence={}
    for name,(size,folders) in movies(video,config,maps).items():
        path=video/"mp4"/f"{name}.mp4"
        dims=(size[0]*len(folders),size[1])
        properties=check_video(path,*dims,len(records))
        if metadata[name]["artifact"]!=file_identity(path,video):
            raise ValueError(f"Encoded file changed before decoding: {name}")
        out=video/"decoded"/name
        blender("decode",path,out,"--size",*dims,"--indices",*indices)
        checks=[]
        for i in indices:
            actual=Image.open(out/f"{i:06d}.png").convert("RGB")
            for column,source in enumerate(folders):
                offset=column*size[0]
                panel=actual.crop((offset,0,offset+size[0],size[1]))
                with Image.open(source/f"{i:06d}.png") as expected:
                    difference=image_difference(panel,expected.convert("RGB"))
                if difference>10.:
                    raise ValueError(f"Decoded frame differs excessively from its indexed source: {name} {i}")
                markers={}
                if name!="kartenvergleich":
                    for key,rect in paired[i]["labels"].items():
                        color=loaded[-1][records[i]["source_frame"],key,source.name]["color_hex"]
                        rgb=[int(color[j:j+2],16) for j in (1,3,5)]
                        markers[key]=pixel_marker(actual,rect,rgb,offset)
                        if markers[key]>55.:
                            raise ValueError(f"Decoded vehicle indicator differs at {name} {i} {key}")
                checks.append(dict(index=i,source_frame=records[i]["source_frame"],panel=column,
                                   mean_absolute_pixel_error=difference,marker_channel_errors=markers))
        evidence[name]=dict(properties=properties,artifact=file_identity(path,video),checks=checks)
    write_manifest(video/"validation.json",dict(passed=True,sample_indices=cases,products=evidence,
                                frames=len(records),overlay_frames=2*len(records),states=len(loaded[-1]),
                                base_sequence_sha256=sequence,input_sources=config["sources"]))


if __name__=="__main__":
    phases=dict(video_capture=capture,video_overlays=overlays,video_map_frames=map_frames,
                video_encoding=encode,video_validation=validate_videos)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=phases)
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    video=args.root/"video"
    phases[args.phase](video,*load_bundle(video))
