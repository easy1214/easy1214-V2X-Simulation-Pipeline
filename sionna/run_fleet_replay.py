"""Bounded WP7 multi-link experiment on a pinned mobility recording."""

import argparse
from collections import Counter
import csv
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import time

import drjit as dr
import mitsuba as mi
import numpy as np
import sionna.rt as rt

from channel_metrics import C_M_S, FREQUENCY_HZ, configure_siso_scene, free_space_pathloss_db
from communication_scenario import DirectedLink, FleetScenario, stationary_endpoint
from fleet_channel import SceneSolver, csv_position, evaluate_frame, row_index
from mobility_replay import CHANNEL_FIELDS, sample_indices
from replay_inputs import load_inputs, read_json
from run_v2v_replay import geometry_audit
from map_manifest import write_manifest

NUMERIC_FIELDS = ("pathloss_db","earliest_delay_ns","mean_delay_ns","rms_delay_spread_ns")
CHANNEL_COLUMNS = (*CHANNEL_FIELDS,"direct_paths","indirect_paths")
FRAME_COLUMNS = ("frame","elapsed_s","simulation_time_s","world_id","strategy","active_links",
                 "solver_calls","solver_wall_s","frame_wall_s","calls")
ERROR_STATES = {"solver_error","geometry_error","zero_gain"}


def export(stream, columns, rows, header=False):
    writer = csv.DictWriter(stream,fieldnames=columns)
    if header:
        writer.writeheader()
    for row in rows:
        writer.writerow({key:json.dumps(value,allow_nan=False) if isinstance(value,(list,tuple,dict)) else value
                         for key,value in row.items()})
    stream.flush()


def compare(a,b,db_tol,ns_tol,check_types=True):
    differences = {key:abs(float(a[key])-float(b[key])) for key in NUMERIC_FIELDS
                   if a[key] is not None and b[key] is not None}
    status_match = (a["status"],a["connection"]) == (b["status"],b["connection"])
    types_match = not check_types or all(a[k] == b[k] for k in ("direct_paths","indirect_paths"))
    comparable = a["status"] in {"ok","no_paths","invalid_geometry","missing_endpoint","invalid_input"}
    if a["status"] == "ok" and b["status"] == "ok":
        numeric_match = (len(differences) == len(NUMERIC_FIELDS)
                         and all(d <= (db_tol if k=="pathloss_db" else ns_tol) for k,d in differences.items()))
        gain_ratio_db = abs(10*math.log10(float(a["total_gain"])/float(b["total_gain"])))
        numeric_match &= gain_ratio_db <= db_tol
        differences["gain_ratio_db"] = gain_ratio_db
    else:
        numeric_match = False if a["status"] == "ok" or b["status"] == "ok" else None
    return dict(pass_all=comparable and status_match and types_match and a["num_paths"] == b["num_paths"]
                and numeric_match is not False,status_match=status_match,types_match=types_match,
                path_count_match=a["num_paths"] == b["num_paths"],numeric_match=numeric_match,differences=differences)


def resource_sample():
    proc = Path("/proc/self/status").read_text().splitlines()
    host = Path("/proc/meminfo").read_text().splitlines()
    current = int(next(line for line in proc if line.startswith("VmRSS:")).split()[1])
    available = int(next(line for line in host if line.startswith("MemAvailable:")).split()[1])
    vram = None
    try:
        table = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_gpu_memory",
                                         "--format=csv,noheader,nounits"],text=True,timeout=3)
        vram = sum(int(value) for pid,value in (line.split(",") for line in table.splitlines())
                   if int(pid) == os.getpid())
    except (OSError,ValueError,subprocess.SubprocessError):
        pass
    return dict(host_rss_kib=current,host_available_kib=available,process_gpu_mib=vram)


def load_reference(files, identities, config):
    run = read_json(files["wp6_run"])
    if (run["identities"] != identities or run["stage"] != "completed"
            or run["frequency_hz"] != FREQUENCY_HZ or run["solver_final"] != config["solver"]
            or run["antenna"] != config["scenario"]["antenna"] or run["rate_hz"] != config["rate_hz"]):
        raise ValueError("WP6 radio or artifact identity mismatch")
    with files["wp6_channels"].open() as stream:
        return list(csv.DictReader(stream))


def freeze_stations(scenario, files, identities):
    placed = {}
    for endpoint,artifact in scenario.stations.items():
        record = read_json(files[artifact])
        if (record["identities"] != identities or record["status"] != "ok"
                or not math.isclose(record["antenna"][1]-record["ground"][1], record["height_m"],abs_tol=1e-8)
                or record["antenna"][::2] != record["ground"][::2]):
            raise ValueError(f"Incompatible stationary endpoint: {endpoint}")
        placed[endpoint] = record
    return placed


def make_plan(selected, position, endpoints, links, reference, exceptional):
    # Use only WP6 published categories and current geometry, before new solves.
    by_frame = {int(row["frame"]):row for row in reference}
    planned = [exceptional]
    for category in ("direct","indirect","none"):
        subset = sorted((i for i in selected if by_frame[position[i]]["connection"] == category),
                        key=lambda i:(float(by_frame[position[i]]["distance_m"]),i))
        if subset:
            planned.extend((subset[0],subset[-1]))
    spread = {}
    for i in selected:
        ends = endpoints[position[i]]
        distances = [math.dist(ends[k.tx]["antenna"],ends[k.rx]["antenna"]) for k in links
                     if ends[k.tx]["status"] == ends[k.rx]["status"] == "ok"]
        spread[i] = max(distances)-min(distances)
    planned.extend((max(spread,key=spread.get),min(spread,key=spread.get)))
    planned.extend(selected[i] for i in np.rint(np.linspace(0,len(selected)-1,8)).astype(int))
    return sorted(list(dict.fromkeys(planned))[:12])


def scaling_benchmark(selected, frames, endpoints, links):
    """Cover time and inter-link separation before evaluating any channel."""
    sizes = {}
    for i in selected:
        state = endpoints[frames[i]["frame"]]
        distances = [math.dist(state[link.tx]["antenna"],state[link.rx]["antenna"])
                     for link in links if state[link.tx]["status"]==state[link.rx]["status"]=="ok"]
        if distances:
            sizes[i] = max(distances)-min(distances)
    if not sizes:
        raise ValueError("No geometrically usable benchmark frame")
    invalid = next((i for i in selected if any(endpoints[frames[i]["frame"]][l.tx]["status"]!="ok"
                                               for l in links)),None)
    exceptional = invalid if invalid is not None else selected[len(selected)//2]
    planned = [exceptional,min(sizes,key=sizes.get),max(sizes,key=sizes.get)]
    planned += [selected[i] for i in np.rint(np.linspace(0,len(selected)-1,8)).astype(int)]
    return sorted(list(dict.fromkeys(planned))[:8]),exceptional,invalid is None


def control(settings,orientation,sender_count=4):
    scene = rt.load_scene()
    configure_siso_scene(scene,rt)
    rx_positions = {"station":(0,6,0),"station_b":(-7,8,2)}
    tx_positions = {"test_a":(10,1.58,0),"test_b":(30,1.58,8),
                    "test_c":(80,1.58,2),"test_d":(200,1.58,1)}
    for i in range(4,sender_count):
        tx_positions[f"test_{i}"] = (50.+i*35,1.58,22.+i)
    result = []
    for order in (list(tx_positions),list(reversed(tx_positions))):
        rx_order = list(rx_positions) if order[0]=="test_a" else list(reversed(rx_positions))
        links = tuple(DirectedLink(tx,rx) for tx in order for rx in rx_order)
        frame = dict(world_id=0,frame=0,elapsed_s=0,simulation_time_s=0)
        endpoints = {key:stationary_endpoint(point) for key,point in (tx_positions | rx_positions).items()}
        rows,work = evaluate_frame(frame,endpoints,links,SceneSolver(scene,rt,dr.sync_thread,orientation),settings,"batch")
        checks = [dict(link_id=row["link_id"],distance_m=row["distance_m"],paths=row["num_paths"],
                       fspl_error_db=row["pathloss_db"]-row["fspl_db"],
                       delay_error_ns=row["earliest_delay_ns"]-row["distance_m"]/C_M_S*1e9) for row in rows]
        result.append(dict(work=work,checks=checks))
    good = all(row["paths"] == 1 and abs(row["fspl_error_db"])<=.02 and abs(row["delay_error_ns"])<=.1
               for item in result for row in item["checks"])
    good &= result[0]["work"]["calls"][0]["tx_ids"] == tuple(reversed(result[1]["work"]["calls"][0]["tx_ids"]))
    good &= result[0]["work"]["calls"][0]["rx_ids"] == tuple(reversed(result[1]["work"]["calls"][0]["rx_ids"]))
    return dict(pass_all=good,runs=result)


def check_full(rows, selected, source_frames, endpoints, links):
    indexed = row_index(rows)
    expected = {(source_frames[i]["frame"],link.id) for i in selected for link in links}
    if set(indexed) != expected:
        raise ValueError("Incomplete frame/link product")
    for i in selected:
        frame = source_frames[i]
        for link in links:
            row = indexed[frame["frame"],link.id]
            source = endpoints[frame["frame"]]
            positions = [(row[field],source[key]["antenna"]) for key,field in (
                (link.tx,"tx_position_m"),(link.rx,"rx_position_m"))]
            positions_match = all((a is None and b is None) or (
                a is not None and b is not None and tuple(a)==tuple(b)) for a,b in positions)
            if ((row["tx_id"],row["rx_id"],row["simulation_time_s"],row["elapsed_s"],row["world_id"])
                    != (link.tx,link.rx,frame["simulation_time_s"],frame["elapsed_s"],frame["world_id"])
                    or not positions_match):
                raise ValueError("Link does not match the synchronized antenna positions")
            has_channel_metrics = any(row[key] is not None for key in NUMERIC_FIELDS)
            if row["rt_wall_s"] is not None or (has_channel_metrics and row["status"] not in ("ok","zero_gain")):
                raise ValueError("Unexpected per-link timing or metric")
            if row["status"] in ERROR_STATES:
                raise ValueError(f"Technical error: {row['status']}")
            if row["status"] in ("ok","no_paths"):
                distance = math.dist(row["tx_position_m"],row["rx_position_m"])
                fspl = 20*math.log10(4*math.pi*distance*FREQUENCY_HZ/C_M_S)
                if abs(distance-row["distance_m"])>1e-8 or abs(fspl-row["fspl_db"])>1e-8:
                    raise ValueError("Distance/FSPL mismatch")
                if row["status"] == "ok" and (abs(row["pathloss_db"]+10*math.log10(row["total_gain"]))>1e-8
                       or min(row["earliest_delay_ns"],row["mean_delay_ns"],row["rms_delay_spread_ns"])<0
                       or row["num_paths"]!=row["direct_paths"]+row["indirect_paths"]):
                    raise ValueError("Inconsistent power/delay result")
                if row["status"] == "no_paths" and (row["num_paths"]!=0 or row["total_gain"]!=0):
                    raise ValueError("Unexpected gain or path count in no-path result")
            elif any(row[key] is not None for key in ("distance_m","fspl_db","total_gain","num_paths")):
                raise ValueError("Metrics present for an invalid endpoint")


def benchmark_stats(work, init_s, samples):
    wall = np.array([w["frame_wall_s"] for w in work])
    links = sum(w["active_links"] for w in work)
    amortized = [w["frame_wall_s"]/w["active_links"] for w in work if w["active_links"]]
    return dict(frames=len(work),links=links,calls=sum(w["solver_calls"] for w in work),
                init_s=init_s,total_s=float(wall.sum()),solver_s=sum(w["solver_wall_s"] for w in work),
                seconds_per_frame=float(wall.mean()),seconds_per_link=float(wall.sum())/links if links else None,
                median_frame_s=float(np.median(wall)),p95_frame_s=float(np.percentile(wall,95)),
                median_amortized_link_s=float(np.median(amortized)) if amortized else None,
                p95_amortized_link_s=float(np.percentile(amortized,95)) if amortized else None,
                resource_samples=samples)


def compare_wp6(reference, main_rows, tolerance):
    results = []
    for stored in reference:
        key = (int(stored["frame"]),stored["link_id"])
        current = main_rows[key]
        old = {k:v if v!="" else None for k,v in stored.items()}
        old["num_paths"] = int(old["num_paths"])
        for field in ("tx_position_m","rx_position_m"):
            if math.dist(csv_position(stored[field]),current[field])>1e-8:
                raise ValueError("WP6 reference antenna position mismatch")
        results.append(dict(frame=key[0],link_id=key[1],**compare(
            current,old,tolerance["db"],tolerance["ns"],check_types=False)))
    return results


def execute(config,out):
    out.mkdir(parents=True,exist_ok=False)
    files,ids,meta,transform,frames,observations = load_inputs(config)
    if version("sionna-rt")!="1.2.2" or not mi.variant().startswith("cuda"):
        raise RuntimeError("The verified Sionna RT 1.2.2 CUDA endpoint ordering is required")
    actors = config["recording"]["seeds"]
    scenario = FleetScenario.from_config(config,actors,meta["em_polarization"])
    scaling = config.get("scaling_validation")
    reference = [] if scaling else load_reference(files,ids,config)
    stations = freeze_stations(scenario,files,ids)
    station_ends = {key:stationary_endpoint(value["antenna"]) for key,value in stations.items()}
    if len(stations)==1:
        write_manifest(out/"rsu.json",next(iter(stations.values())))
    settings = config["solver"]
    orientation = meta["em_polarization"]["orientation_rad"]
    geometry = geometry_audit(files,meta,transform,frames,observations,config["geometry"],actors)
    with (out/"geometry.csv").open("x",newline="") as stream:
        export(stream,tuple(dict.fromkeys(k for row in geometry for k in row)),geometry,header=True)
    endpoints = {frame["frame"]:dict(station_ends) for frame in frames}
    for row in geometry:
        endpoints[row["frame"]][row["vehicle_id"]] = row
    counts = Counter(row["status"] for row in geometry)
    limits = config["geometry"]
    if (counts["geometry_error"] or (len(geometry)-counts["ok"])/len(geometry)>limits["max_unvalidated_fraction"]
            or (counts["geometry_inconsistent"]+counts["possible_building"])/len(geometry)>limits["max_inconsistent_fraction"]):
        raise ValueError("Geometric compatibility gate failed")
    selected = list(sample_indices(len(frames),config["rate_hz"]))
    synthetic = False
    if scaling:
        by_actor = {key:dict(Counter(r["status"] for r in geometry if r["vehicle_id"]==key)) for key in actors}
        if (counts["geometry_inconsistent"]+counts["possible_building"]>scaling["geometry_hard_invalid_limit"]
                or any(c.get("ok",0)/len(frames)<scaling["geometry_min_per_vehicle"] for c in by_actor.values())):
            write_manifest(out/"run.json",dict(stage="geometry_rejected",geometry_counts=dict(counts),
                                              geometry_by_vehicle=by_actor,artifacts=config["artifacts"]))
            return 2
        planned,exceptional,synthetic = scaling_benchmark(selected,frames,endpoints,scenario.links)
        special = {"frame":frames[exceptional]["frame"]}
    else:
        special = config["geometry_probe"]
        exceptional = next(i for i,f in enumerate(frames) if f["frame"] == special["frame"])
        if endpoints[special["frame"]][special["endpoint"]]["status"] != special["expected"]:
            raise ValueError("Known WP6 geometry flag did not match")
        planned = make_plan(selected,[f["frame"] for f in frames],endpoints,scenario.links,reference,exceptional)
    repeats = [selected[i] for i in np.rint(np.linspace(0,len(selected)-1,4 if scaling else 8)).astype(int)]
    tol = config["comparison"]
    report = dict(stage="planned",schema_version=3,models={"fspl_db":"FSPL","pathloss_db":"Sionna RT"},
                  software={k:version(k) for k in ("sionna-rt","mitsuba","drjit")}, backend=mi.variant(),
                  artifacts=config["artifacts"],identities=ids,stations=stations,antenna=meta["em_polarization"],
                  frequency_hz=FREQUENCY_HZ,solver=settings,geometry_counts=dict(counts),rate_hz=config["rate_hz"],
                  selected=len(selected),links=[link.id for link in scenario.links],wall_budget_s=config["full_budget_s"],
                  comparison=tol, benchmark_frames=[frames[i]["frame"] for i in planned],
                  repeat_frames=[frames[i]["frame"] for i in repeats],target_on_grid=exceptional in selected,
                  synthetic_geometry_probe=synthetic)
    if scaling:
        report["geometry_by_vehicle"] = by_actor
    write_manifest(out/"run.json",report)
    report["los_control"] = control(settings,orientation,len({link.tx for link in scenario.links}))
    write_manifest(out/"run.json",report)
    if not report["los_control"]["pass_all"]:
        raise RuntimeError("LOS tensor permutation control failed")

    before = time.perf_counter()
    scene = rt.load_scene(str(files["scene"]),merge_shapes=False)
    configure_siso_scene(scene,rt)
    dr.sync_thread()
    report.update(scene_initialization_s=time.perf_counter()-before,scene_frequency_hz=float(scene.frequency[0]))

    def evaluate(i,solve,strategy,links=scenario.links,params=settings,benchmark=False):
        frame = frames[i]
        states = endpoints[frame["frame"]]
        if benchmark and synthetic and i==exceptional:
            key = scenario.links[-1].tx
            states = dict(states,**{key:dict(states[key],status="missing_road_mesh")})
        return evaluate_frame(frame,states,links,solve,params,strategy)

    benchmarks = {}
    samples_by_strategy = {}
    warmups = {}
    with (out/"benchmark_channels.csv").open("x",newline="") as channels, (out/"benchmark_frames.csv").open("x",newline="") as timing:
        export(channels,("strategy",*CHANNEL_COLUMNS),[],header=True)
        export(timing,FRAME_COLUMNS,[],header=True)
        for strategy in ("batch","separate"):
            before = time.perf_counter()
            solve = SceneSolver(scene,rt,dr.sync_thread,orientation)
            init_s = time.perf_counter()-before
            _, warmup = evaluate(planned[0],solve,strategy)
            warmups[strategy] = warmup
            rows, work = [], []
            samples = [resource_sample()]
            for i in planned:
                values,measured = evaluate(i,solve,strategy,benchmark=True)
                rows.extend(values)
                work.append(measured)
                export(channels,("strategy",*CHANNEL_COLUMNS),[dict(row,strategy=strategy) for row in values])
                export(timing,FRAME_COLUMNS,[measured])
                if i == planned[len(planned)//2]:
                    samples.append(resource_sample())
            samples.append(resource_sample())
            benchmarks[strategy] = row_index(rows)
            samples_by_strategy[strategy] = benchmark_stats(work,init_s,samples)
    report["performance"] = samples_by_strategy
    report["warmups"] = warmups
    report["speedup_batch"] = samples_by_strategy["separate"]["total_s"]/samples_by_strategy["batch"]["total_s"]
    left,right = benchmarks["batch"],benchmarks["separate"]
    comparisons = [dict(frame=k[0],link_id=k[1],**compare(left[k],right[k],tol["db"],tol["ns"])) for k in left]
    write_manifest(out/"benchmark_differences.json",comparisons)
    problem = [item for item in comparisons if not item["pass_all"]]
    report["benchmark_mismatching_links"] = len(problem)
    report["geometry_probe"] = [dict(row,batch_status=row["status"],separate_status=right[key]["status"])
                                for key,row in left.items() if key[0] == special["frame"]]
    if any(row["status"] in ERROR_STATES for row in right.values()):
        report["stage"]="separate_reference_failed"
        write_manifest(out/"run.json",report)
        return 2
    # Change one condition per call: reverse order, or increase samples at the
    # same frame. Use up to three distinct frames (six extra solver calls).
    sensitivity = []
    if scaling and problem:
        report["stage"]="batch_validation_failed"
        write_manifest(out/"run.json",report)
        return 2
    if problem:
        probe_ids = list(dict.fromkeys(p["frame"] for p in problem))[:3]
        for frame_id in probe_ids:
            i = next(i for i in planned if frames[i]["frame"]==frame_id)
            for label,links,params in (
                ("reversed_tx",tuple(reversed(scenario.links)),settings),
                ("samples_x4",scenario.links,dict(settings,samples_per_src=settings["samples_per_src"]*4)),
            ):
                values,work = evaluate(i,SceneSolver(scene,rt,dr.sync_thread,orientation),"batch",links,params)
                sensitivity.append(dict(variant=label,work=work,rows=values))
        write_manifest(out/"benchmark_sensitivity.json",sensitivity)
    chosen = "separate" if problem else "batch"
    estimate = samples_by_strategy[chosen]["seconds_per_frame"]*len(selected)
    report.update(stage="selected",strategy=chosen,estimated_s=estimate,extra_solver_calls=len(sensitivity))
    write_manifest(out/"run.json",report)
    if estimate>config["full_budget_s"]:
        return 3

    solve = SceneSolver(scene,rt,dr.sync_thread,orientation)
    values_all, work_all = [], []
    full_resources = []
    start = time.perf_counter()
    with (out/"channel.csv").open("x",newline="") as channels, (out/"frame_timing.csv").open("x",newline="") as timing:
        export(channels,CHANNEL_COLUMNS,[],header=True)
        export(timing,FRAME_COLUMNS,[],header=True)
        for index,i in enumerate(selected):
            if time.perf_counter()-start>config["full_budget_s"]:
                report["stage"] = "wall_budget_exhausted"
                write_manifest(out/"run.json",report)
                return 3
            rows,work = evaluate(i,solve,chosen)
            values_all.extend(rows)
            work_all.append(work)
            export(channels,CHANNEL_COLUMNS,rows)
            export(timing,FRAME_COLUMNS,[work])
            if index%75 == 0:
                full_resources.append(resource_sample())
                if full_resources[-1]["host_available_kib"] < 2*1024**2:
                    report.update(stage="host_memory_pressure",full_resources=full_resources)
                    write_manifest(out/"run.json",report)
                    return 3
    report["full_wall_s"] = time.perf_counter()-start
    full_resources.append(resource_sample())
    report.update(stage="checking",full_resources=full_resources,
                  main_performance=benchmark_stats(work_all,0,full_resources))
    write_manifest(out/"run.json",report)
    check_full(values_all,selected,frames,endpoints,scenario.links)
    main_rows = row_index(values_all)
    repeat_rows = [row for i in repeats for row in evaluate(i,solve,chosen)[0]]
    with (out/"repeat_channels.csv").open("x",newline="") as stream:
        export(stream,CHANNEL_COLUMNS,repeat_rows,header=True)
    repeat_check = [dict(frame=key[0],link_id=key[1],**compare(main_rows[key],row,tol["repeat_db"],tol["repeat_ns"]))
                    for key,row in row_index(repeat_rows).items()]
    write_manifest(out/"repeat_differences.json",repeat_check)

    if not scaling:
        wp6 = compare_wp6(reference,main_rows,tol)
        write_manifest(out/"wp6_differences.json",wp6)
        report["wp6_pass"] = sum(row["pass_all"] for row in wp6)
    report.update(stage="completed",channel_counts=dict(Counter(row["status"] for row in values_all)),
                  rows=len(values_all),
                  repeat_pass=sum(row["pass_all"] for row in repeat_check),repeat_rows=len(repeat_check),
                  process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write_manifest(out/"run.json",report)
    return 0


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    raise SystemExit(execute(read_json(args.config),args.output))
