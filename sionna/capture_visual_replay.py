"""Record one RGB sequence while replaying archived poses on an owned CARLA server."""

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import shutil
import socket
import subprocess
import time

import carla
import numpy as np
from PIL import Image

from video_replay import (Camera, FrameJoin, check_actors, indicator_anchor, load_video_input,
                          recover_xodr_readback, validate_capture, world_points)
from replay_inputs import read_json
from map_manifest import write_manifest
from supervise_map_validation import memory_sample, stop_owned


def xyz(v):
    return [v.x,v.y,v.z]


def euler(r):
    return [r.pitch,r.yaw,r.roll]


def carla_pose(p,r):
    return carla.Transform(carla.Location(*p),carla.Rotation(pitch=r[0],yaw=r[1],roll=r[2]))


def select_camera(cam,points):
    """Fit the complete pose bounds with HUD margins using one slight tilt."""
    pos = np.asarray(points)
    center = (pos.min(axis=0)+pos.max(axis=0))/2
    pitch = -78.
    candidates = []
    for yaw in (0.,90.,180.,270.):
        rotation = carla.Rotation(pitch=pitch,yaw=yaw)
        forward = np.asarray(xyz(rotation.get_forward_vector()))
        for height in range(250,2201,5):
            pose = carla_pose((center-forward*(height/-forward[2])).tolist(),[pitch,yaw,0.])
            pixels,valid = cam.project(pos,pose.get_inverse_matrix())
            if valid.all() and ((pixels>= [105,155]) & (pixels<[cam.width-105,cam.height-140])).all():
                candidates.append((height,yaw,pose))
                break
    if not candidates:
        raise RuntimeError("No fixed camera can enclose the trajectory with the requested margins")
    return min(candidates,key=lambda item:item[:2])[2]


def ready(process,port,log,timeout=180):
    until = time.monotonic()+timeout
    error = None
    while time.monotonic()<until:
        if process.poll() is not None:
            raise RuntimeError(f"CARLA exited {process.returncode}")
        client = carla.Client("127.0.0.1",port,1)
        client.set_timeout(6.)
        try:
            version = client.get_server_version()
            client.set_timeout(10.)
            if version=="0.9.15" and client.get_world().get_map().name:
                client.set_timeout(25.)
                return client
        except RuntimeError as err:
            error = err
            sample = resource_row(process,"startup")
            with log.open("a") as stream:
                stream.write(json.dumps(dict(sample,error=str(err)))+"\n")
            if sample["host_available_kib"]<8*1024**2:
                raise RuntimeError("Host memory reserve reached during CARLA startup")
        time.sleep(1.5)
    raise RuntimeError(f"CARLA readiness timed out: {error}")


def resource_row(server,phase):
    group = os.getpgid(server.pid)
    available,group_rss = memory_sample((group,))
    rss = next(int(l.split()[1]) for l in Path("/proc/self/status").read_text().splitlines() if l.startswith("VmRSS:"))
    server_rss = max(0,group_rss-rss) if group==os.getpgrp() else group_rss
    gpu = subprocess.run(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],
                         capture_output=True,text=True,timeout=3)
    return dict(phase=phase,host_available_kib=available,server_rss_kib=server_rss,client_rss_kib=rss,
                gpu_total_used_mib=[int(s) for s in gpu.stdout.splitlines()] if gpu.returncode==0 else None)


def capture(args,config,loaded,pilot,server,report):
    started = time.monotonic()
    inputs,ids,_,frames,profile,wp8,_ = loaded
    frame_by_id = {f["frame"]:f for f in frames}
    take = frames if args.full else [frame_by_id[key] for key in config["pilot_frames"]]
    if not args.full and not (1<=len(take)<=5 and len({f["frame"] for f in take})==len(take)):
        raise ValueError("Pilot requires one to five distinct source frames")
    client = ready(server,args.port,args.output/"startup.jsonl",getattr(args,"startup_timeout",180))
    report["startup_and_input_s"] = time.monotonic()-started
    generation = carla.OpendriveGenerationParameters(**profile["generation_parameters"])
    submitted = inputs["xodr"].read_bytes()
    data = submitted.decode("utf-8")
    if hashlib.sha256(submitted).hexdigest()!=ids["xodr"]:
        raise ValueError("XODR changed prior to load")
    world = client.generate_opendrive_world(data,generation)
    loaded = world.get_map().to_opendrive()
    if loaded!=data and recover_xodr_readback(loaded)!=submitted:
        raise ValueError("CARLA OpenDRIVE readback differs")
    report.update(map_name=world.get_map().name,xodr_sha256=ids["xodr"],generation=profile["generation_parameters"],
                  map_readback="exact" if loaded==data else "UTF-8 byte widening reversed")
    old_settings = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = .05
    settings.no_rendering_mode = False
    world.apply_settings(settings)
    world.set_weather(getattr(carla.WeatherParameters,profile["weather"]))
    actors = {}
    sensor = None
    try:
        by_id = {car["vehicle_id"]:car for car in take[0]["vehicles"]}
        for key in wp8["vehicle_ids"]:
            car = by_id[key]
            bp = world.get_blueprint_library().find(profile["vehicle"]["blueprint"])
            bp.set_attribute("role_name",f"visual_replay_{key}")
            actor = world.spawn_actor(bp,carla_pose(car["position"],car["orientation_deg"]))
            actors[key] = actor
            actor.set_autopilot(False)
            actor.set_simulate_physics(False)
        check_actors({k:a.id for k,a in actors.items()},by_id)
        boxes = {k:dict(center=xyz(a.bounding_box.location),extent=xyz(a.bounding_box.extent)) for k,a in actors.items()}
        for box in boxes.values():
            if math.dist(box["extent"],profile["vehicle"]["bounds_extent_m"])>1e-4:
                raise ValueError("Replay actor dimensions differ from F1")
        station = next(iter(wp8["stations"].values()))
        points = [world_points(car["position"],car["orientation_deg"],
                               indicator_anchor(**boxes[car["vehicle_id"]]))
                  for frame in frames for car in frame["vehicles"]]
        points.append(station["antenna_carla_road_equivalent"])
        cam = Camera(**config["camera"])
        location = select_camera(cam,points)
        if pilot is not None and (xyz(location.location)!=pilot["camera_position"] or euler(location.rotation)!=pilot["camera_angles"]):
            raise ValueError("Full-run camera differs from the validated pilot")
        if getattr(args,"managed",False):
            from render_replay_overlays import label_positions

            projected,visible=cam.project(points,location.get_inverse_matrix())
            if not visible.all():
                raise ValueError("The fixed camera cannot show every vehicle and the station")
            for i in range(len(frames)):
                anchors=projected[i*len(actors):(i+1)*len(actors)]
                label_positions(dict(zip(actors,anchors,strict=True)),projected[-1],(cam.width,cam.height))
            report["camera_layout_frames_checked"]=len(frames)
        blueprint = world.get_blueprint_library().find("sensor.camera.rgb")
        for key,value in dict(image_size_x=cam.width,image_size_y=cam.height,fov=cam.fov,sensor_tick=0.,
                              enable_postprocess_effects="false").items():
            blueprint.set_attribute(key,str(value))
        sensor = world.spawn_actor(blueprint,location)
        report.update(camera_spec=config["camera"],camera_position=xyz(location.location),camera_angles=euler(location.rotation),
                      vehicles={k:dict(replay_actor_id=a.id,source_actor_id=by_id[k]["actor_id"],blueprint=a.type_id,**boxes[k])
                                for k,a in actors.items()},rsu=station,source_frames=[f["frame"] for f in take],
                      buildings_bbox_count=len(world.get_level_bbs(carla.CityObjectLabel.Buildings)),
                      resources=[resource_row(server,"before_ticks")])
        write_manifest(args.output/"capture.json",report)
        capture_frames(args,world,client,sensor,actors,take,cam,boxes,station,server,report)
    finally:
        if sensor is not None:
            sensor.stop()
            sensor.destroy()
        for actor in actors.values():
            actor.destroy()
        world.apply_settings(old_settings)


def capture_frames(args,world,client,sensor,actors,take,cam,boxes,station,server,report):
    images = args.output/"rgb"
    images.mkdir()
    packets = queue.Queue(maxsize=12)
    overflow = []
    join = FrameJoin()
    rows = []
    peak_pending = peak_queue = 0
    max_position_error = max_angle_error = 0.

    def enqueue(image):
        nonlocal peak_queue
        try:
            packets.put_nowait(image)
            peak_queue = max(peak_queue,packets.qsize(),1)
        except queue.Full:
            overflow.append(image.frame)

    sensor.listen(enqueue)
    started = time.monotonic()
    with (args.output/"rgb_index.jsonl").open("x") as stream:
        def drain(wait=0.):
            nonlocal peak_queue
            peak_queue = max(peak_queue,packets.qsize())
            while True:
                if overflow:
                    raise RuntimeError("RGB callback queue overflow")
                try:
                    image = packets.get(timeout=wait)
                except queue.Empty:
                    break
                wait = 0.
                row = join.receive(image.frame)
                if row is None:
                    continue
                if (image.width,image.height)!=(cam.width,cam.height) or abs(image.fov-cam.fov)>1e-4:
                    raise ValueError("Unexpected CARLA image intrinsics")
                if abs(image.timestamp-row["replay_time_s"])>1e-4:
                    raise ValueError("RGB timestamp differs from replay snapshot")
                matrix = image.transform.get_inverse_matrix()
                points = [v["anchor_carla_m"] for v in row["vehicles"].values()]
                points.append(station["antenna_carla_road_equivalent"])
                pixels,visible = cam.project(points,matrix)
                if not visible.all():
                    raise ValueError(f"An overlay anchor is outside the capture at {image.frame}")
                for value,pixel in zip(row["vehicles"].values(),pixels[:-1],strict=True):
                    value["anchor_px"]=pixel.tolist()
                destination = images/f"{row['image_index']:06d}.png"
                Image.frombytes("RGB",(image.width,image.height),image.raw_data,"raw","BGRX").save(destination,compress_level=1)
                row.update(sensor_frame=image.frame,sensor_time_s=image.timestamp,world_to_camera=matrix,
                           sensor_width=image.width,sensor_height=image.height,sensor_fov_deg=image.fov,
                           rsu_px=pixels[-1].tolist(),image=str(destination.relative_to(args.output)),
                           sha256=hashlib.sha256(destination.read_bytes()).hexdigest())
                stream.write(json.dumps(row,allow_nan=False)+"\n")
                stream.flush()
                rows.append(row)

        for _ in range(6):
            join.ignore(world.tick(10.))
            drain(.25)
        for i,frame in enumerate(take):
            if time.monotonic()-started>420:
                raise TimeoutError("Capture wall-time budget exceeded")
            cars = {c["vehicle_id"]:c for c in frame["vehicles"]}
            outcome = client.apply_batch_sync([carla.command.ApplyTransform(a.id,carla_pose(
                cars[key]["position"],cars[key]["orientation_deg"])) for key,a in actors.items()],False)
            if any(item.has_error() for item in outcome):
                raise RuntimeError("ApplyTransform failed")
            replay = world.tick(10.)
            snap = world.get_snapshot()
            if snap.frame!=replay:
                raise RuntimeError("Unexpected tick owner")
            record = dict(image_index=i,source_frame=frame["frame"],source_world_id=frame["world_id"],
                          source_time_s=frame["elapsed_s"],source_simulation_time_s=frame["simulation_time_s"],
                          replay_frame=replay,replay_time_s=snap.timestamp.elapsed_seconds,vehicles={})
            for key,actor in actors.items():
                actual = snap.find(actor.id).get_transform()
                p,r = xyz(actual.location),euler(actual.rotation)
                goal = cars[key]
                position_error = math.dist(p,goal["position"])
                angle_error = max(abs((a-b+180)%360-180) for a,b in zip(r,goal["orientation_deg"]))
                max_position_error = max(max_position_error,position_error)
                max_angle_error = max(max_angle_error,angle_error)
                if position_error>.025 or angle_error>.1:
                    raise ValueError(f"Replay pose error at {frame['frame']}: {key} {position_error}, {angle_error}")
                record["vehicles"][key] = dict(replay_actor_id=actor.id,actual_position_m=p,actual_angles_deg=r,
                    anchor_carla_m=world_points(p,r,indicator_anchor(**boxes[key])).tolist())
            join.expect(replay,record)
            peak_pending = max(peak_pending,len(join.pending))
            # Keep the world on this pose until the RGB packet is received.
            # Advancing while the renderer was still capturing yielded duplicate tags in the pilot.
            until = time.monotonic()+3.
            while replay in join.pending and time.monotonic()<until:
                drain(max(0.,until-time.monotonic()))
            if replay in join.pending:
                raise TimeoutError(f"No matching RGB packet for replay tick {replay}")
            if i%50==0:
                resources = resource_row(server,i)
                report["resources"].append(resources)
                if resources["host_available_kib"] < 4096*1024 or shutil.disk_usage(images).free<12*1024**3:
                    raise RuntimeError("Host RAM or disk reserve reached")
        drain(.5)
    join.finish()
    ordered = validate_capture(rows,[f["frame"] for f in take])
    digest = hashlib.sha256("".join(row["sha256"] for row in ordered).encode()).hexdigest()
    report.update(complete=True,rows=len(rows),duration_wall_s=time.monotonic()-started,base_sequence_sha256=digest,
                  max_position_error_m=max_position_error,max_angle_error_deg=max_angle_error,
                  pending_peak=peak_pending,queue_capacity=packets.maxsize,queue_peak=peak_queue,
                  disk_rgb_bytes=sum((args.output/r["image"]).stat().st_size for r in rows))
    report["resources"].append(resource_row(server,"finished"))


def launch(args,config,loaded,pilot):
    args.output.mkdir(parents=True,exist_ok=False)
    if shutil.disk_usage(args.output).free < 32*1024**3:
        raise RuntimeError("Requires 32 GiB free for capture and offline products")
    live = subprocess.check_output(["ps","-eo","stat=,comm="],text=True).splitlines()
    if any(fields[1].startswith("CarlaUE4") and not fields[0].startswith("Z")
           for fields in (line.split(None,1) for line in live) if len(fields)==2):
        raise RuntimeError("Existing CARLA server detected")
    for p in (args.port,args.port+1,args.port+2):
        with socket.socket() as test:
            test.bind(("127.0.0.1",p))
    command = ["./CarlaUE4.sh","-RenderOffScreen",f"-carla-rpc-port={args.port}"]
    managed=getattr(args,"managed",False)
    report = dict(complete=False,input_sources=config["sources"],command=command,
                  scope="visual_pose_replay")
    with (args.output/"carla.log").open("x") as log:
        process = subprocess.Popen(command,cwd=args.carla_dir,stdout=log,stderr=subprocess.STDOUT,
                                   start_new_session=not managed)
        try:
            capture(args,config,loaded,pilot,process,report)
        except Exception as error:
            report.update(complete=False,error=str(error))
            raise
        finally:
            write_manifest(args.output/"capture.json",report)
            if managed:
                # The external phase watchdog owns the group, including the UE4 child of this shell.
                if process.poll() is None:
                    process.terminate()
                process.wait(timeout=5)
            else:
                stop_owned(process)


def main(args):
    config = read_json(args.config)
    loaded = load_video_input(config)
    pilot = None
    if args.full:
        pilot = read_json(args.pilot/"capture.json")
        gate = read_json(args.pilot/"visual_acceptance.json")
        if (not pilot["complete"] or not gate["accepted"] or pilot["input_sources"]!=config["sources"]
                or pilot["camera_spec"]!=config["camera"] or pilot["source_frames"]!=config["pilot_frames"]
                or gate["base_sequence_sha256"]!=pilot["base_sequence_sha256"]):
            raise ValueError("Full capture requires the accepted matching five-frame pilot")
    lock = Path(f"/tmp/wp9_carla_{os.getuid()}.lock")
    with lock.open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        launch(args,config,loaded,pilot)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--full",action="store_true")
    p.add_argument("--pilot",type=Path)
    p.add_argument("--carla-dir",type=Path,default=Path(__file__).resolve().parents[1]/"carla")
    p.add_argument("--port",type=int,default=2000)
    args = p.parse_args()
    if args.full and args.pilot is None:
        p.error("--full requires --pilot")
    main(args)
