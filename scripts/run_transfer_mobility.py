"""Execute a frozen, map-independent single-vehicle discovery campaign."""

import argparse
import faulthandler
import hashlib
import json
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

from analyze_transfer_map import load_plan
from diagnose_carla_map import record_drive, wait_for_world
from experimental_map_validation import edge_id, lane_id, random_prefix
from map_manifest import file_identity, write_manifest
from run_experimental_map_validation import RandomWindows, Waypoints
from supervise_map_validation import STALL_PROBE, memory_sample, stop_owned
from transfer_mobility_evidence import (classify_trial, compare_rows, coverage, empty_checkpoint,
                                        finalize_status, learn, network_change, repeat_choices,
                                        require_checkpoint)
from validate_transfer_world import compare_readback

FRAME_TIMEOUT_S = 14
PORT = 2000
TM_PORT = 8000


def read_json(path):
    return json.loads(path.read_text())


def campaign_inputs(run, static):
    plan = load_plan(run,static)
    artifact = read_json(static/"analysis.json")
    inventory = artifact["inventory"]
    initial = artifact["initial_mobility_evidence"]
    if initial != dict(status="untested",excluded_edges=[],observations=[]) or any(
        edge["observations"] or edge["mobility_status"]!="untested" for edge in inventory["edges"].values()
    ):
        raise ValueError("A new transfer campaign requires empty initial evidence")
    cases = plan["discovery"]
    if (len(cases)!=8 or plan["max_runs"]!=12 or plan["repeat_rules"]["problem_max"]!=2
            or plan["repeat_rules"]["success_max"]!=2 or plan["seconds"]!=60
            or plan["step_s"]!=.05 or plan["recovery"] or plan["expected_frames"]!=1200
            or len({c["id"] for c in cases})!=len(cases) or len({c["seed"] for c in cases})!=len(cases)):
        raise ValueError("Unexpected frozen campaign configuration")
    manifest = read_json(run/"map_manifest.json")
    if manifest["carla_load"]["status"]!="confirmed" or manifest["shoulders"]["enabled"]:
        raise ValueError("Expected the confirmed, unmodified OpenDRIVE map")
    for case in cases:
        corridor = case["path"]
        if (len(corridor)<2 or case["start_lane"]!=corridor[0]
                or case["target_edge"]!=edge_id(*corridor[-2:])
                or any(edge_id(a,b) not in inventory["edges"] for a,b in zip(corridor,corridor[1:]))
                or inventory["assessment"]["candidates"][case["start_lane"]]["spawn"]!=case["spawn"]):
            raise ValueError(f"Unverified target corridor for {case['id']}")
    return plan,inventory,campaign_profile(run,static,artifact,plan)


def campaign_profile(run,static,artifact,plan):
    manifest = read_json(run/"map_manifest.json")
    return dict(identity=artifact["identity"],analysis_sha256=plan["analysis_sha256"],
                   plan_sha256=file_identity(static/"test_plan.json")["sha256"],
                   manifest_sha256=file_identity(run/"map_manifest.json")["sha256"],
                   carla_version=read_json(run/"static_world.json")["version"],
                   generation_parameters=manifest["carla_load"]["parameters"],vehicle=plan["vehicle"],
                   seconds=plan["seconds"],step_s=plan["step_s"],speed_kmh=plan["speed_kmh"],
                   weather=plan["weather"],traffic_lights=plan["traffic_lights"],
                   recovery=False,shoulders=manifest["shoulders"]["enabled"],world_lifecycle="new_server_per_trial",
                   traffic_manager=dict(synchronous=True,auto_lane_change=False,port=TM_PORT),
                   fall_detector=dict(drop_m=.75,downward_m_s=1.,frames=3),post_fall_seconds=2,
                   seed_rule="frozen case seed for TM and independent Python route windows",
                   lane_ids=sorted(artifact["inventory"]["lanes"]))


class PlannedWindows(RandomWindows):
    """Offer the frozen initial corridor, then choose seeded short continuations."""

    def __init__(self,waypoints,edges,case):
        super().__init__(waypoints,edges,(),case["seed"],poll_intent=False)
        self.case = case

    def plan(self,start,elapsed):
        if self.report["path_windows"]:
            return super().plan(start,elapsed)
        prefix = self.case["path"]
        continuation = random_prefix(prefix[-1],self.edges,self.rng,self.width)
        self.path = [*prefix,*continuation[1:]]
        points = self.waypoints.coordinates(self.path,start)
        self.report["path_windows"].append(dict(elapsed_s=elapsed,lanes=self.path,
                                                coordinates=[[p.x,p.y,p.z] for p in points]))
        return points


class CorridorWindows(PlannedWindows):
    """Keep the original TM controller and optionally lower its target on bends."""

    def observe(self, waypoint, row):
        super().observe(waypoint,row)
        if waypoint is None or not self.case.get("bend_speed_kmh"):
            return
        curved = lane_id(waypoint) in self.case["bend_lanes"]
        speed = self.case["bend_speed_kmh"] if curved else self.case["normal_speed_kmh"]
        if speed!=getattr(self,"speed",self.case["normal_speed_kmh"]):
            self.tm.set_desired_speed(self.actor,speed)
            self.report.setdefault("speed_changes",[]).append(dict(elapsed_s=row["elapsed_s"],
                                   lane=lane_id(waypoint),speed_kmh=speed))
            self.speed=speed


def worker(run,trial,expected_config_sha256=None):
    import carla

    faulthandler.enable()
    raw_config = (trial/"configuration.json").read_bytes()
    if expected_config_sha256 is not None and hashlib.sha256(raw_config).hexdigest()!=expected_config_sha256:
        raise ValueError("Trial configuration changed between admission and the worker")
    config = json.loads(raw_config)
    if config.get("stall_probe"):
        faulthandler.register(signal.SIGUSR1,all_threads=True)
    case,profile = config["case"],config["profile"]
    report = dict(id=config["id"],status="in_progress",case=case,profile_sha256=config["profile_sha256"])
    start = time.monotonic()
    try:
        try:
            client,standard = wait_for_world(carla,"127.0.0.1",PORT,config.get("ready_timeout_s",70))
        except RuntimeError:
            report["termination"]="startup_timeout"
            raise
        report["startup_s"] = time.monotonic()-start
        write_manifest(trial/"diagnosis.json",report)
        report["standard_world"] = standard.get_map().name
        versions = [client.get_client_version(),client.get_server_version()]
        if any(version!=profile["carla_version"] for version in versions):
            raise ValueError(f"Incompatible CARLA build: {versions}")
        if standard.get_settings().synchronous_mode or standard.get_actors().filter("vehicle.*"):
            raise ValueError("Dedicated server already has a tick owner or vehicles")
        xodr=run/read_json(run/"map_manifest.json")["carla_load"]["selected"]["path"]
        data = xodr.read_bytes()
        if hashlib.sha256(data).hexdigest()!=profile["identity"]["xodr_sha256"]:
            raise ValueError("XODR changed before loading")
        client.set_timeout(45.)
        world = client.generate_opendrive_world(data.decode(),carla.OpendriveGenerationParameters(
                                                **profile["generation_parameters"]))
        carla_map = world.get_map()
        report.update(world_id=world.id,map_load_elapsed_s=time.monotonic()-start,
                      readback=compare_readback(carla_map.to_opendrive(),data),versions=versions)
        mapper = Waypoints(carla_map)
        keys = set(profile["lane_ids"])
        live = {edge_id(a,b):dict(source=a,target=b) for a,b in mapper.topology if a in keys and b in keys and a!=b}
        if set(live)!=set(config["edge_ids"]):
            raise ValueError("Live directed graph differs from frozen analysis")
        allowed = {k:live[k] for k in config["allowed_edge_ids"]} if "allowed_edge_ids" in config else live
        if any(edge_id(a,b) not in allowed for a,b in zip(case["path"],case["path"][1:])):
            raise ValueError("Planned prefix is outside the trial graph")
        start_wp = carla_map.get_waypoint_xodr(*case["spawn"])
        if lane_id(start_wp)!=case["start_lane"]:
            raise ValueError("Frozen start cannot be resolved")
        if expected_config_sha256 is not None:
            from math import dist
            from diagnose_carla_map import xyz

            report["start_waypoint_error_m"] = dist(xyz(start_wp.transform.location),case["position_m"])
            if report["start_waypoint_error_m"]>.001:
                raise ValueError("Live start waypoint differs from the reviewed position")
        args = SimpleNamespace(client=client,tm_port=TM_PORT,step=profile["step_s"],seed=case["seed"],
                 vehicle=profile["vehicle"],path_json=None,spawn_lane=case["spawn"],start=None,spawn_index=0,
                 goal=None,plan_goal=False,avoid=[],route_distance=160,raster=None,probe=[],
                 tm_target_kmh=profile["speed_kmh"],tm_turn=None,shutdown_tm_after_run=True,
                 limit_post_fall=True,hard_duration_limit=True,seconds=profile["seconds"],post_fall_seconds=2,
                 raycast_stride=config.get("raycast_stride",1),stream_collisions=config.get("stream_collisions",False),
                 min_drop=.75,min_downward_speed=1,fall_frames=3)
        write_manifest(trial/"diagnosis.json",report)
        record_drive(carla,world,carla_map,args,trial,report,routing=CorridorWindows(mapper,allowed,case))
        report["status"] = "completed"
    except Exception as error:
        report.update(status="failed",error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report["worker_elapsed_s"] = time.monotonic()-start
        write_manifest(trial/"diagnosis.json",report)


def read_rows(path):
    rows = []
    tail = False
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    tail = True
                    break
                rows.append(json.loads(line))
    return rows,tail


def assert_server_free():
    procs = subprocess.check_output(["ps","-eo","stat=,comm="],text=True).splitlines()
    if any(c.startswith("CarlaUE4") and not state.startswith("Z")
           for state,c in map(lambda line:line.strip().split(None,1),filter(str.strip,procs))):
        raise RuntimeError("An existing CARLA process is active")
    for port in (PORT,PORT+1,PORT+2,TM_PORT):
        with socket.socket() as test:
            test.settimeout(1.)
            if test.connect_ex(("127.0.0.1",port))==0:
                raise RuntimeError(f"CARLA or Traffic Manager port is in use: {port}")


def wait_until_server_free(timeout=6.):
    deadline = time.monotonic()+timeout
    while True:
        try:
            assert_server_free()
            return
        except RuntimeError:
            if time.monotonic()>=deadline:
                raise
            time.sleep(.25)


def gpu_total():
    if not shutil.which("nvidia-smi"):
        return None
    try:
        probe = subprocess.run(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],
                               capture_output=True,text=True,timeout=2.)
        return list(map(int,probe.stdout.split())) if probe.returncode==0 else None
    except (ValueError,subprocess.TimeoutExpired):
        return None


def execute(run,trial,carla_dir,plan,batch_deadline,*,stall_probe=False,shared_server=None,config_sha256=None):
    if shared_server is None:
        assert_server_free()
    start = last_progress = time.monotonic()
    previous = 0
    abort = None
    sampled_stall = False
    with ((trial/"server.log").open("x") as server_log,
          (trial/"client.log").open("x") as worker_log,
          (trial/"resources.jsonl").open("x",buffering=1) as samples):
        server = shared_server or subprocess.Popen(["./CarlaUE4.sh","-nullrhi","-nosound"],cwd=carla_dir,
                                  stdout=server_log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            command = [sys.executable,__file__,str(run),str(trial),"--worker"]
            if config_sha256 is not None:
                command.extend(("--config-sha256",config_sha256))
            job = subprocess.Popen(command,
                                   stdout=worker_log,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                while job.poll() is None:
                    free,server_rss,client_rss = memory_sample((server.pid,job.pid))
                    now = time.monotonic()
                    frames = trial/"frames.jsonl"
                    size = frames.stat().st_size if frames.exists() else 0
                    if size!=previous:
                        last_progress,previous = now,size
                    samples.write(json.dumps(dict(seconds=now-start,host_available_kib=free,
                        server_rss_kib=server_rss,client_rss_kib=client_rss,frame_bytes=size,
                        gpu_total_mib=gpu_total(),disk_free_bytes=shutil.disk_usage(trial).free))+"\n")
                    if (free<plan["minimum_host_available_gib"]*1024**2
                            or server_rss+client_rss>plan["maximum_owned_rss_gib"]*1024**2):
                        abort = "memory_limit"
                    elif now >= batch_deadline:
                        abort = "batch_wall_limit"
                    elif shutil.disk_usage(trial).free<1024**3:
                        abort = "disk_limit"
                    elif now-start>=plan["per_case_wall_s"]:
                        abort = "trial_wall_limit"
                    elif size and now-last_progress>=plan.get("frame_timeout_s",FRAME_TIMEOUT_S):
                        abort = "frame_watchdog"
                    elif server.poll() is not None:
                        abort = "server_exit"
                    if abort:
                        break
                    if stall_probe and size and not sampled_stall and now-last_progress>=4:
                        sampled_stall = True
                        job.send_signal(signal.SIGUSR1)
                        with (trial/"stall_probe.log").open("x") as stream:
                            try:
                                subprocess.run([sys.executable,"-c",STALL_PROBE],stdout=stream,
                                               stderr=subprocess.STDOUT,timeout=4)
                            except subprocess.TimeoutExpired:
                                print("Read-only probe exceeded 4 real seconds",file=stream)
                    time.sleep(1.)
                if abort is None and job.returncode:
                    abort = "worker_error"
            finally:
                stop_owned(job)
        finally:
            if shared_server is None:
                stop_owned(server)
    path=trial/"diagnosis.json"
    report=read_json(path) if path.exists() else dict(status="failed")
    if abort:
        termination=report.get("termination",abort) if abort=="worker_error" else abort
        report.update(status="failed",termination=termination,error=report.get("error",abort))
    report["supervised_wall_s"] = time.monotonic()-start
    write_manifest(path,report)
    return report


def run_campaign(run,static,out,carla_dir,resume=False, *, prepared=None, end_by=None,before_trial=None):
    plan,inventory,profile = campaign_inputs(run,static) if prepared is None else prepared
    assert_server_free()
    if resume:
        if (out/"campaign_summary.json").exists():
            raise ValueError("This campaign is already complete")
        checkpoint=read_json(out/"checkpoint.json")
        require_checkpoint(checkpoint,profile)
    else:
        out.mkdir(exist_ok=False)
        checkpoint = empty_checkpoint(profile,inventory)
        finalize_status(checkpoint)
        write_manifest(out/"checkpoint.json",checkpoint)
    previous_seconds=sum(a["report"]["supervised_wall_s"] for a in checkpoint["attempts"])
    started = time.monotonic()
    deadline = started+plan["batch_wall_s"]-previous_seconds
    if end_by is not None:
        deadline=min(end_by,deadline)

    def trial(case,repeated=None):
        name = f"R_{case['id']}" if repeated else case["id"]
        folder=out/name
        if len(checkpoint["attempts"])>=plan["max_runs"]:
            raise ValueError("Frozen plan exceeded the validation budget")
        if before_trial is not None:
            before_trial(case,repeated,checkpoint["attempts"])
        config=dict(id=name,case=case,profile=profile,
                    profile_sha256=checkpoint["profile_sha256"],edge_ids=sorted(inventory["edges"]))
        if "ready_timeout_s" in plan:
            config["ready_timeout_s"]=plan["ready_timeout_s"]
        if "allowed_edge_ids" in plan:
            config["allowed_edge_ids"]=plan["allowed_edge_ids"]
        if before_trial is not None:
            config["stream_collisions"] = True
        if folder.exists():
            # Resume a setup that failed before creating even a process log.
            if (not resume or {p.name for p in folder.iterdir()}!={"configuration.json"}
                    or read_json(folder/"configuration.json")!=config):
                raise RuntimeError(f"Refusing to overwrite an existing trial: {folder}")
        else:
            folder.mkdir()
            write_manifest(folder/"configuration.json",config)
        # A recently stopped Unreal world can retain the listener during shutdown.
        # This wait runs before spawning a trial and counts against the batch deadline.
        wait_until_server_free(max(0.,min(45.,deadline-time.monotonic())) if before_trial else 6.)
        if time.monotonic()>=deadline:
            return False
        execution = {"config_sha256":file_identity(folder/"configuration.json")["sha256"]} if before_trial else {}
        report=execute(run,folder,carla_dir,plan,deadline,**execution)
        rows,truncated=read_rows(folder/"frames.jsonl")
        collisions,collision_tail=read_rows(folder/"collisions.jsonl")
        if truncated or collision_tail:
            report.update(status="failed",error="Incomplete JSONL tail",partial_line=True)
            write_manifest(folder/"diagnosis.json",report)
        result=classify_trial(rows,collisions,report,case,plan,inventory["edges"])
        attempt=dict(id=name,case=case,repeat_of=repeated,summary=result,report=report,
                     frames=file_identity(folder/"frames.jsonl",out) if (folder/"frames.jsonl").exists() else None,
                     collisions=file_identity(folder/"collisions.jsonl",out) if (folder/"collisions.jsonl").exists() else None)
        if repeated:
            original=next(a for a in checkpoint["attempts"] if a["id"]==repeated)
            initial,_=read_rows(out/repeated/"frames.jsonl")
            attempt["repeat_comparison"]=dict(compare_rows(initial,rows),
                same_start=original["report"].get("start_transform")==report.get("start_transform"),
                same_vehicle=original["report"].get("actor_type")==report.get("actor_type"),
                same_seed=original["case"]["seed"]==case["seed"],
                same_transitions=[x["id"] for x in original["summary"]["observed_transitions"]]
                                  ==[x["id"] for x in result["observed_transitions"]],
                original_fall=original["summary"]["fall"],repeat_fall=result["fall"],
                original_finish=original["report"].get("termination") or original["summary"]["finish_reason"],
                repeat_finish=report.get("termination") or result["finish_reason"])
        write_manifest(folder/"summary.json",attempt)
        checkpoint["attempts"].append(attempt)
        learn(checkpoint,attempt)
        finalize_status(checkpoint)
        write_manifest(out/"checkpoint.json",checkpoint)
        print(f"{name}: {result['category']} ({len(rows)} frames)",flush=True)
        return report.get("termination") not in {"memory_limit","batch_wall_limit","disk_limit"}

    completed={a["id"] for a in checkpoint["attempts"]}
    finished_discovery=True
    for case in plan["discovery"]:
        if case["id"] in completed:
            continue
        if time.monotonic()>=deadline or not trial(case):
            finished_discovery=False
            break
    if finished_discovery:
        for attempt in repeat_choices([a for a in checkpoint["attempts"] if not a["repeat_of"]],plan):
            if f"R_{attempt['id']}" in completed:
                continue
            if time.monotonic()>=deadline or not trial(attempt["case"],attempt["id"]):
                break
    require_checkpoint(checkpoint,profile)
    write_manifest(out/"campaign_summary.json",dict(coverage=coverage(checkpoint["attempts"],inventory),
                   network=network_change(inventory,checkpoint),seconds=time.monotonic()-started+previous_seconds,
                   input_bindings=profile,excluded_edges=checkpoint["excluded_edges"],
                   discovery_completed=finished_discovery,attempts=len(checkpoint["attempts"])))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map",type=Path)
    parser.add_argument("static_or_trial",type=Path)
    parser.add_argument("output",nargs="?",type=Path)
    parser.add_argument("--carla-dir",type=Path,default=Path("carla"))
    parser.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    parser.add_argument("--config-sha256",help=argparse.SUPPRESS)
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    if args.worker:
        worker(args.map.resolve(),args.static_or_trial.resolve(),args.config_sha256)
    elif args.verify:
        campaign_inputs(args.map.resolve(),args.static_or_trial.resolve())
    else:
        if not args.output:
            parser.error("output required")
        run_campaign(args.map.resolve(),args.static_or_trial.resolve(),args.output.resolve(),
                     args.carla_dir.resolve(),args.resume)


if __name__=="__main__":
    main()
