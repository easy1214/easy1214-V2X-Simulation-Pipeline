"""Experimental, bounded A1 replay on the WP4 static scene."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import resource
import subprocess
import sys
import time

import drjit as dr
import mitsuba as mi
import numpy as np
import sionna.rt as rt

from channel_metrics import (
    C_M_S, FREQUENCY_HZ, antenna_distance, configure_siso_scene, free_space_pathloss_db, sionna_link_metrics,
)
from communication_scenario import Scenario, choose_reference_vehicle, stationary_endpoint
from rsu_geometry import place_rsu
from coordinate_transform import xyz_array
from replay_inputs import load_inputs
from mobility_replay import (
    CHANNEL_FIELDS, RX, TX, calculate, frame_label, metric_comparison, pose_arrays,
    sample_indices,
)
from validate_coordinate_alignment import load_meshes, read_json, surface_hits, write_csv

from map_manifest import write_manifest


def geometry_audit(files, meta, transform, frames, observations, limits, actor_ids=(TX,RX)):
    rows, to_project = [], []
    for frame,(found,issues) in zip(frames,observations,strict=True):
        for vehicle_id in actor_ids:
            car = found.get(vehicle_id,{})
            row = dict(**frame_label(frame),vehicle_id=vehicle_id,actor_id=car.get("actor_id"),
                       status=issues.get(vehicle_id,"pending"),road_id=None,lane_id=None,actor=None,
                       antenna=None,road_hit=None,road_height_residual_m=None,actor_clearance_m=None,
                       antenna_clearance_m=None,possible_building=None)
            rows.append(row)
            if row["status"]!="pending":
                continue
            reference = car.get("exact_driving") or car.get("reference_waypoint")
            try:
                if not reference or xyz_array(reference["position"]).shape != (3,):
                    raise ValueError("Missing or invalid road reference")
            except (TypeError, ValueError, KeyError):
                row["status"]="missing_road_reference"
                continue
            row.update(road_id=reference["road_id"],lane_id=reference["lane_id"])
            to_project.append((row,car,reference["position"]))
    if not to_project:
        return rows
    try:
        road_shift = xyz_array(meta["road_placement_sionna_m"])
        actor, antenna = pose_arrays(transform,[c["position"] for _,c,_ in to_project],
                                     [c["orientation_deg"] for _,c,_ in to_project],
                                     meta["virtual_antenna_local_m"],road_shift)
        projected_wp = transform.forward([r for _,_,r in to_project])+road_shift
        up = transform.export.direction(None,[0,0,1])
        meshes = load_meshes(files["scene"])
        roads = mi.load_dict({"type":"scene",**{k:v for k,v in meshes.items() if "_roads_" in k}})
        roofs = mi.load_dict({"type":"scene",**{k:v for k,v in meshes.items() if "buildings-roof" in k}})
        road_hit,road = surface_hits(roads,actor,up)
        building_hit,roof = surface_hits(roofs,np.concatenate((actor,antenna)),up)
    except (RuntimeError, ValueError, TypeError, ArithmeticError, subprocess.SubprocessError) as error:
        for row,_,_ in to_project:
            row.update(status="geometry_error",error=str(error))
        return rows

    # In this specific Y-up scene the virtual offset is applied above the validated road layer.
    # A roof projection is a conservative building-footprint flag, not a closed-volume test.
    for i,(row,_,_) in enumerate(to_project):
        inside = any(bool(building_hit[j]) and float((roof[j]-point)@up) > .05
                     for j,point in ((i,actor[i]),(i+len(actor),antenna[i])))
        row.update(actor=actor[i].tolist(),antenna=antenna[i].tolist(),road_hit=bool(road_hit[i]),
                   possible_building=inside)
        if inside:
            row["status"]="possible_building"
        elif not road_hit[i]:
            row["status"]="missing_road_mesh"
        else:
            residual = float((road[i]-projected_wp[i])@up)
            body = float((actor[i]-road[i])@up)
            phase_center = float((antenna[i]-road[i])@up)
            row.update(road_height_residual_m=residual,actor_clearance_m=body,antenna_clearance_m=phase_center)
            passed = (abs(residual)<=limits["road_reference_height_error_m"]
                      and limits["actor_clearance_m"][0]<=body<=limits["actor_clearance_m"][1]
                      and limits["antenna_clearance_m"][0]<=phase_center<=limits["antenna_clearance_m"][1])
            row["status"] = "ok" if passed else "geometry_inconsistent"
    return rows


def spread_indices(indices, count):
    if len(indices)<=count:
        return list(indices)
    return [indices[i] for i in np.rint(np.linspace(0,len(indices)-1,count)).astype(int)]


def stationary_control(meta, settings):
    scene=rt.load_scene()
    configure_siso_scene(scene,rt)
    orientation=meta["em_polarization"]["orientation_rad"]
    fixed=(0,6,0)
    moving=[(30,1.58,0),(50,1.58,0)]
    scene.add(rt.Receiver(name="control_rsu",position=fixed,orientation=orientation))
    for index,p in enumerate(moving):
        scene.add(rt.Transmitter(name=f"control_vehicle{index}",position=p,orientation=orientation))
    solver_settings=dict(settings,max_depth=1,specular_reflection=False)
    paths=rt.PathSolver()(scene=scene,**solver_settings)
    rows=[]
    for index,p in enumerate(moving):
        m=sionna_link_metrics(paths,tx_index=index)
        d=antenna_distance(p,fixed)
        rows.append(dict(tx_index=index,distance_m=d,paths=m.num_paths,
                         delay_error_ns=(m.earliest_delay_s-d/C_M_S)*1e9,
                         fspl_error_db=m.pathloss_db-free_space_pathloss_db(d)))
    passed=all(row["paths"]==1 and abs(row["delay_error_ns"])<=.1 and abs(row["fspl_error_db"])<=.02 for row in rows)
    return {"pass":passed,"stationary_rsu":fixed,"a_shape":list(paths.a[0].shape),
            "tau_shape":list(paths.tau.shape),"valid_shape":list(paths.valid.shape),"links":rows}


def investigate_solver(results,evaluate,baseline,out):
    """Use up to two evenly spaced distance extremes per observed link class."""
    trials=[]
    for connection in ("direct","indirect","none"):
        options=sorted((r for r in results if r[1]["connection"]==connection),
                       key=lambda r:(r[1]["distance_m"],r[0]))
        for i,base in spread_indices(options,2):
            trials.append(dict(base,variant="main",reference_connection=connection))
            for variant,settings in (("samples_x4",dict(baseline,samples_per_src=baseline["samples_per_src"]*4)),
                                     ("depth_plus_1",dict(baseline,max_depth=baseline["max_depth"]+1))):
                trials.append(dict(evaluate(i,settings),variant=variant,reference_connection=connection))
    if trials:
        write_csv(out/"sensitivity.csv",trials)
    return 2*(len(trials)//3)


def main(args):
    config = read_json(args.config)
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    files,identities,meta,transform,frames,observations = load_inputs(config)
    if not mi.variant().startswith("cuda"):
        raise RuntimeError(f"Expected CUDA, got {mi.variant()}")
    actors = config.get("recording",{}).get("seeds",{TX:61,RX:202644})
    scenario = Scenario.from_config(config,actors,meta["em_polarization"])
    report=dict(stage="geometry",file_hashes=config["artifacts"],identities=identities,
                frequency_hz=FREQUENCY_HZ,backend=mi.variant(),antenna=meta["em_polarization"],
                limits=config["geometry"],rate_hz=config["rate_hz"],frame_step_s=.05,
                wall_budget_s=config["full_budget_s"])
    write_manifest(out/"run.json",report)
    geometry=geometry_audit(files,meta,transform,frames,observations,config["geometry"],actors)
    write_csv(out/"geometry.csv",geometry)
    report["geometry_counts"]=dict(Counter(row["status"] for row in geometry))
    report["geometry_by_vehicle"]={key:dict(Counter(row["status"] for row in geometry if row["vehicle_id"]==key))
                                   for key in actors}
    endpoints={}
    for row in geometry:
        endpoints.setdefault(row["frame"],{})[row["vehicle_id"]]=row
    all_valid=[i for i,f in enumerate(frames) if all(r["status"]=="ok" for r in endpoints[f["frame"]].values())]
    hard_invalid=sum(row["status"] in ("geometry_inconsistent","possible_building") for row in geometry)
    if ("geometry_error" in report["geometry_counts"] or
            1-len(all_valid)/len(frames)>config["geometry"]["max_unvalidated_fraction"]
            or hard_invalid/len(geometry)>config["geometry"]["max_inconsistent_fraction"]):
        report.update(stage="geometry_rejected",valid_frames=len(all_valid))
        write_manifest(out/"run.json",report)
        return 2
    report["valid_frames_all_vehicles"]=len(all_valid)
    tx_id,rx_id=scenario.tx,scenario.rx
    stationary=None
    if scenario.mode=="v2i":
        placement,candidates=place_rsu(files["scene"],transform,meta,observations,scenario.rsu_height_m)
        placement.update(identities=identities,candidates_count=len(candidates),
                         accepted_count=sum(c["status"]=="ok" for c in candidates))
        write_manifest(out/"rsu.json",placement)
        write_csv(out/"rsu_candidates.csv",candidates)
        stationary=stationary_endpoint(placement["antenna"])
        rankings=choose_reference_vehicle(endpoints,stationary)
        report["vehicle_selection"]=rankings
        tx_id=rankings[0]["vehicle_id"] if tx_id=="auto" else tx_id
        for row in endpoints.values():
            row[rx_id]=stationary
        report["stationary_control"]=stationary_control(meta,config["solver"])
        if not report["stationary_control"]["pass"]:
            report["stage"]="stationary_control_rejected"
            write_manifest(out/"run.json",report)
            return 4
    report.update(stage="performance",mode=scenario.mode,link_id=f"{tx_id}->{rx_id}")
    all_valid=[i for i,f in enumerate(frames)
               if all(endpoints[f["frame"]][key]["status"]=="ok" for key in (tx_id,rx_id))]
    if not all_valid:
        report["stage"]="no_valid_link_frames"
        write_manifest(out/"run.json",report)
        return 2
    # One static Sionna scene, devices created once and moved between independent solver calls.
    started=time.perf_counter()
    scene=rt.load_scene(str(files["scene"]),merge_shapes=False)
    configure_siso_scene(scene,rt)
    orientation=meta["em_polarization"]["orientation_rad"]
    first=endpoints[frames[all_valid[0]]["frame"]]
    tx=rt.Transmitter(name=tx_id,position=first[tx_id]["antenna"],orientation=orientation)
    rx=rt.Receiver(name=rx_id,position=first[rx_id]["antenna"],orientation=orientation)
    scene.add(tx)
    scene.add(rx)
    dr.sync_thread()
    report["scene_initialization_s"]=time.perf_counter()-started
    report["scene_frequency_readback_hz"]=float(scene.frequency[0])
    solver=rt.PathSolver()
    baseline=config["solver"]
    higher=dict(baseline,samples_per_src=config["sample_check"]["higher_samples"])

    def evaluate(index, settings):
        frame=frames[index]
        def solve(tx_position,rx_position):
            tx.position=tx_position
            if stationary is None:
                rx.position=rx_position
            paths=solver(scene=scene,**settings)
            dr.sync_thread()
            return paths
        return calculate(frame,endpoints[frame["frame"]],solve,tx_id=tx_id,rx_id=rx_id)

    selected=list(sample_indices(len(frames),config["rate_hz"]))
    if stationary is None:
        # Cover distance quantiles and time endpoints. At most 20 combined calls.
        ordered=sorted(all_valid,key=lambda i:(math.dist(endpoints[frames[i]["frame"]][tx_id]["antenna"],
                                                        endpoints[frames[i]["frame"]][rx_id]["antenna"]),i))
        indices=sorted(set(spread_indices(ordered,6)+[all_valid[0],all_valid[-1]]))
        sensitivity=spread_indices([i for i in ordered if i in indices],4)
        base={i:evaluate(i,baseline) for i in indices}
        changes=[]
        for i in sensitivity:
            high=evaluate(i,higher)
            changes.append(dict(base[i],variant="baseline"))
            changes.append(dict(high,variant="higher_samples"))
        stable=all(metric_comparison(a,b,config["sample_check"]["pathloss_db"],config["sample_check"]["delay_ns"])
                   for a,b in zip(changes[::2],changes[1::2]))
        chosen=baseline if stable else higher
        repetition=[]
        by_frame={r["frame"]:r for r in changes[1::2]}
        # Repeat 4 of the actual chosen settings, rather than a different solver budget.
        for i in sensitivity:
            control=(base[i] if stable else by_frame[frames[i]["frame"]])
            repeat=evaluate(i,chosen)
            repetition.extend([dict(control,variant="reference"),dict(repeat,variant="repeat")])
        write_csv(out/"performance.csv",[dict(r,variant="baseline") for i,r in base.items() if i not in sensitivity]+changes)
        write_csv(out/"repeats.csv",repetition)
        repeat_pass=all(metric_comparison(a,b,1e-5,1e-4) for a,b in zip(repetition[::2],repetition[1::2]))
        typical=[r["rt_wall_s"] for r in (list(base.values()) if stable else changes[1::2]) if r["rt_wall_s"] is not None]
        all_valid_set = set(all_valid)
        estimate = (float(np.median(typical))*sum(i in all_valid_set for i in selected)
                    if typical else math.inf)
        report.update(performance_calls=len(base)+len(sensitivity)*2,selected_count=len(selected),
                      sensitivity_pass=stable,repeat_pass=repeat_pass,repeat_count=len(sensitivity),
                      solver_baseline=baseline,solver_final=chosen,
                      estimated_rt_s=estimate if math.isfinite(estimate) else None)
        if not repeat_pass or estimate>=config["full_budget_s"] or any(
                row["status"]=="calculation_error" for row in list(base.values())+changes):
            report.update(stage="performance_rejected")
            write_manifest(out/"run.json",report)
            return 3

    else:
        chosen=baseline
        report.update(selected_count=len(selected),solver_final=chosen)
    report["stage"]="full"
    write_manifest(out/"run.json",report)
    started=time.perf_counter()
    outcomes=Counter()
    results=[]
    with (out/"channel.csv").open("x",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=CHANNEL_FIELDS)
        writer.writeheader()
        for i in selected:
            if time.perf_counter()-started>config["full_budget_s"]:
                report["stage"]="wall_budget_exhausted"
                break
            result=evaluate(i,chosen)
            results.append((i,result))
            writer.writerow(result)
            stream.flush()
            outcomes[result["status"]]+=1
    if report["stage"]=="full":
        report["stage"]="completed"
    full_wall_s=time.perf_counter()-started
    if stationary is not None and report["stage"]=="completed":
        sensitivity_start=time.perf_counter()
        report["sensitivity_calls"]=investigate_solver(results,evaluate,baseline,out)
        report["sensitivity_wall_s"]=time.perf_counter()-sensitivity_start
    report.update(channel_counts=dict(outcomes),full_wall_s=full_wall_s,
                  process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write_manifest(out/"run.json",report)
    return int(report["stage"]!="completed" or outcomes["calculation_error"]>0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config",type=Path)
    parser.add_argument("output",type=Path)
    sys.exit(main(parser.parse_args()))
