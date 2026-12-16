"""Load an archived XODR on an owned CARLA server and collect static evidence."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

from diagnose_carla_map import wait_for_world, xyz, surface_sample
from experimental_map_validation import lane_id
from load_xodr import load_map
from map_manifest import write_manifest
from supervise_map_validation import memory_sample, stop_owned


def survey(carla_map):
    points = [w for w in carla_map.generate_waypoints(5.) if str(w.lane_type)=="Driving"]
    graph = sorted({(lane_id(a),lane_id(b)) for a,b in carla_map.get_topology()
                    if str(a.lane_type)==str(b.lane_type)=="Driving"})
    if not points or not graph:
        raise ValueError("No driving samples or directed topology")
    coords = list(zip(*(xyz(w.transform.location) for w in points)))
    return points,dict(waypoints_5m=len(points),topology=graph,
                       bounds_m=[[min(axis),max(axis)] for axis in coords],
                       represented_lanes=len({lane_id(w) for w in points}))


def compare_readback(text, submitted):
    raw = text.encode("utf-8")
    decoded = b"".join(bytes([ord(c)&255]) if 0xff80<=ord(c)<=0xffff else c.encode() for c in text)
    if raw==submitted:
        return "byte_identical"
    if decoded==submitted:
        return "byte_widening_reversed"
    raise ValueError("Server readback differs after known encoding correction")


def worker(run, ready_timeout=125):
    import carla

    manifest = json.loads((run/"map_manifest.json").read_text())
    xodr = (run/manifest["carla_load"]["selected"]["path"]).resolve()
    initial = time.monotonic()
    try:
        client,_ = wait_for_world(carla,"127.0.0.1",2000,ready_timeout)
    except RuntimeError:
        write_manifest(run/"startup_failure.json",{"status":"startup_timeout"})
        raise
    ready = time.monotonic()-initial
    load_map(xodr,run/"map_manifest.json")
    client = carla.Client("127.0.0.1",2000)
    client.set_timeout(25.)
    world = client.get_world()
    server = world.get_map()
    submitted = xodr.read_bytes()
    readback = compare_readback(server.to_opendrive(),submitted)
    points,live = survey(server)
    _,offline = survey(carla.Map("static_transfer",submitted.decode("utf-8")))
    rays = []
    # Spread the static probes across the measured waypoint list.
    for index in sorted({round(j*(len(points)-1)/39) for j in range(40)}):
        w = points[index]
        sample = surface_sample(carla,world,xyz(w.transform.location))
        sample.update(lane=lane_id(w),s_m=w.s,junction=w.is_junction)
        rays.append(sample)
    live_edges,offline_edges = map(set,(live.pop("topology"),offline.pop("topology")))
    write_manifest(run/"static_world.json",dict(version=client.get_server_version(),map_name=server.name,
                   readback=readback,readiness_s=ready,wall_s=time.monotonic()-initial,
                   spawnpoints=len(server.get_spawn_points()),live=live,offline=offline,
                   live_edges=len(live_edges),offline_edges=len(offline_edges),
                   live_only=sorted(live_edges-offline_edges),offline_only=sorted(offline_edges-live_edges),
                   rays=rays,ray_counts=dict(Counter("error" if r["hits"] is None else
                                                    "hit" if r["hits"] else "no_hit" for r in rays))))


def supervise(run,carla_dir, *, startup_timeout=125, deadline=None, minimum_ram=8, maximum_rss=12):
    procs = subprocess.check_output(["ps","-eo","stat=,comm="],text=True).splitlines()
    if any(c.startswith("CarlaUE4") and not state.startswith("Z")
           for state,c in map(lambda line:line.strip().split(None,1),filter(str.strip,procs))):
        raise RuntimeError("An existing CARLA process is active")
    for port in (2000,2001,2002):
        with socket.socket() as test:
            test.settimeout(1.)
            if test.connect_ex(("127.0.0.1",port))==0:
                raise RuntimeError(f"CARLA port is occupied: {port}")
    started = time.monotonic()
    gpu = shutil.which("nvidia-smi")
    with ((run/"static_server.log").open("x") as server_log,
          (run/"static_worker.log").open("x") as worker_log,
          (run/"static_resources.jsonl").open("x",buffering=1) as samples):
        server = subprocess.Popen(["./CarlaUE4.sh","-nullrhi","-nosound"],cwd=carla_dir,
                                  stdout=server_log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            job = subprocess.Popen([sys.executable,__file__,str(run),"--worker",
                                    "--ready-timeout",str(startup_timeout)],stdout=worker_log,
                                   stderr=subprocess.STDOUT,start_new_session=True)
            try:
                while job.poll() is None:
                    free,server_rss,job_rss = memory_sample((server.pid,job.pid))
                    elapsed = time.monotonic()-started
                    gpu_used = None
                    if gpu:
                        try:
                            info = subprocess.run([gpu,"--query-gpu=memory.used","--format=csv,noheader,nounits"],
                                                  capture_output=True,text=True,timeout=2.)
                            gpu_used = list(map(int,info.stdout.split())) if info.returncode==0 else None
                        except (ValueError,subprocess.TimeoutExpired):
                            pass
                    samples.write(json.dumps(dict(seconds=elapsed,host_available_kib=free,
                                  server_rss_kib=server_rss,client_rss_kib=job_rss,gpu_total_mib=gpu_used,
                                  disk_free_bytes=shutil.disk_usage(run).free))+"\n")
                    if (free<minimum_ram*1024**2 or server_rss+job_rss>maximum_rss*1024**2
                            or shutil.disk_usage(run).free<1024**3 or (deadline is not None and time.monotonic()>=deadline)):
                        raise TimeoutError("Static load reached resource budget")
                    if elapsed>startup_timeout+70 or server.poll() is not None:
                        raise RuntimeError("Static load reached resource/startup budget")
                    time.sleep(1.)
                if job.returncode:
                    raise RuntimeError("Static CARLA worker failed; see static_worker.log")
            finally:
                stop_owned(job)
        finally:
            stop_owned(server)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--worker",action="store_true")
    p.add_argument("--ready-timeout",type=float,default=125)
    p.add_argument("--carla-dir",type=Path,default=Path("carla"))
    a=p.parse_args()
    worker(a.run.resolve(),a.ready_timeout) if a.worker else supervise(
        a.run.resolve(),a.carla_dir.resolve(),startup_timeout=a.ready_timeout)
