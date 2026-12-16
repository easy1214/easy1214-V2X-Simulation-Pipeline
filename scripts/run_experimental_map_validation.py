"""Run single-vehicle trials on a dedicated, already started CARLA server."""

import argparse
import faulthandler
from collections import defaultdict
from contextlib import nullcontext
from itertools import groupby
import hashlib
import json
import math
from pathlib import Path
import random
import signal
import sys
import tempfile
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

from diagnose_carla_map import record_drive, wait_for_world, xyz
from experimental_map_validation import (
    RULE_VERSION, PROBLEM, allowed_edges, classification, edge_id, graph_statistics,
    lane_id, observation, profile_key, random_prefix, reachable_from, require_compatible,
    section_evidence, split_lane, static_inventory, summarise_drive, test_order,
)
from experimental_spawn_selection import assess_navigation, assess_network, choose_spawn
from experimental_iterative_validation import (
    complete_recording, fall_attribution, network_snapshot, outcomes, replay_key, stop_reason, trajectory_signature,
    update_edges,
)
from map_manifest import CARLA_PARAMETERS, write_manifest


class Waypoints:
    def __init__(self, carla_map):
        self.map = carla_map
        self.buckets = defaultdict(list)
        topology = carla_map.get_topology()
        self.topology = [(lane_id(a),lane_id(b)) for a,b in topology]
        for wp in [*carla_map.generate_waypoints(2.0),*(w for pair in topology for w in pair)]:
            if str(wp.lane_type) == "Driving":
                self.buckets[lane_id(wp)].append(wp)
        for key,bucket in self.buckets.items():
            bucket.sort(key=lambda wp:wp.s,reverse=split_lane(key)[2]>0)

    def coordinates(self, path, start):
        points = []
        last = None
        for index,key in enumerate(path):
            for wp in self.buckets[key]:
                if index == 0 and (wp.s-start.s)*(-1 if start.lane_id>0 else 1)<0.02:
                    continue
                loc = wp.transform.location
                if last is None or loc.distance(last)>0.05:
                    points.append(loc)
                    last = loc
        return points


class RandomWindows:
    def __init__(self, waypoints, edges, excluded, seed, width=4, *, poll_intent=True):
        self.waypoints = waypoints
        self.edges = edges
        self.excluded = set(excluded)
        self.rng = random.Random(seed)
        self.width = width
        self.poll_intent = poll_intent
        self.warned = set()

    def prepare(self, start, report):
        self.report = report
        report.update(path_windows=[], intent_warnings=[])
        self.previous_lane = lane_id(start)
        self.points = self.plan(start,0.0)
        return bool(self.points)

    def begin(self, tm, actor):
        self.tm,self.actor = tm,actor
        self.tm.set_path(self.actor, self.points, True)

    def plan(self, start, elapsed):
        key = lane_id(start)
        self.path = random_prefix(key,self.edges,self.rng,self.width)
        points = self.waypoints.coordinates(self.path,start)
        if len(self.path)<2 or not points:
            self.report["navigation_finish"] = "no_allowed_continuation"
            return []
        self.report["path_windows"].append({"elapsed_s":elapsed,"lanes":self.path,
                                            "coordinates":[xyz(p) for p in points]})
        return points

    def observe(self, waypoint, row):
        if waypoint is None or row["status"] in ("fall_candidate","fall_detected","falling"):
            return
        current = lane_id(waypoint)
        if self.poll_intent and self.excluded and row["frame"] % 5 == 0:
            try:
                actions = self.tm.get_all_actions(self.actor)
            except (RuntimeError, AttributeError, IndexError) as error:
                # CARLA 0.9.15 can expose an absent buffer as IndexError.
                self.report.setdefault("intent_api_error",str(error))
                self.report["intent_api_error_count"] = self.report.get("intent_api_error_count", 0) + 1
                actions = []
            future = [lane_id(w) for _,w in actions if w is not None]
            chain = [key for key, _ in groupby([current,*future])]
            for a,b in zip(chain,chain[1:]):
                key = edge_id(a,b)
                if key in self.excluded and key not in self.warned:
                    self.warned.add(key)
                    self.report["intent_warnings"].append({"edge":key,"elapsed_s":row["elapsed_s"]})
        if current == self.path[-1] and current != self.previous_lane:
            points = self.plan(waypoint,row["elapsed_s"])
            if points:
                self.tm.set_path(self.actor, points, True)
        self.previous_lane = current


def driving_start(lane, geometry, distance=4.4):
    road,section,number = split_lane(lane)
    start,end=geometry["start_s"],geometry["end_s"]
    station = max(start+0.25,end-distance) if number<0 else min(end-0.25,start+distance)
    return road,number,station


def test_goal(path, geometry):
    road,section,number = split_lane(path[-1])
    start,end=geometry["start_s"],geometry["end_s"]
    inset=min(12.0,0.75*(end-start))
    return road,number,start+inset if number<0 else end-inset


def choose_test(key, inventory):
    lane = inventory["lanes"]
    e = inventory["edges"][key]
    source,target=e["source"],e["target"]
    # Reach a downstream waypoint so entering a connector alone is not a pass.
    outgoing=[v["target"] for v in inventory["edges"].values()
              if v["source"]==target and v["target"]!=source]
    path=[source,target]
    if outgoing and (lane[target]["junction"]!=-1 or lane[target]["end_s"]-lane[target]["start_s"]<8):
        path.append(min(outgoing))
    return driving_start(source,lane[source]), test_goal(path,lane[path[-1]]), path


def nearby_shared_start(inventory, blocked, restricted):
    """Choose a shared start near a discovered problem; otherwise use a branching lane."""
    candidates = [k for k,v in inventory["lanes"].items() if v["spawn_candidate"]]
    incoming = defaultdict(list)
    for edge in inventory["edges"].values():
        incoming[edge["target"]].append(edge["source"])
    distances = {}
    pending = []
    for key in sorted(blocked):
        source=inventory["edges"][key]["source"]
        distances[source]=0
        pending.append(source)
    for source in pending:
        for pred in incoming[source]:
            if pred not in distances:
                distances[pred]=distances[source]+1
                pending.append(pred)
    counts = defaultdict(int)
    for edge in restricted.values():
        counts[edge["source"]]+=1
    options = [k for k in candidates if counts[k]>0]
    if not options:
        return None
    if not blocked:
        return min(options,key=lambda k:(-counts[k],k))
    return min(options,key=lambda k:(distances.get(k,math.inf),-counts[k],k))


def inspect_vehicle(world, blueprint):
    available=world.get_map().get_spawn_points()
    if not available:
        raise RuntimeError("The CARLA map offers no spawn for physical profile inspection")
    actor=world.try_spawn_actor(blueprint,available[0])
    if actor is None:
        raise RuntimeError("Could not spawn the vehicle for physical profile inspection")
    try:
        physics=actor.get_physics_control()
        wheels=physics.wheels
        # CARLA returns world-space wheel positions in cm. Distances are invariant to spawn pose.
        return {"blueprint":blueprint.id,"mass_kg":physics.mass,"drag_coefficient":physics.drag_coefficient,
                "bounds_extent_m":xyz(actor.bounding_box.extent),
                "wheel_distance_matrix_cm":[round(w.position.distance(v.position),2)
                    for i,w in enumerate(wheels) for v in wheels[i+1:]],
                "wheel_max_steer_deg":[w.max_steer_angle for w in wheels],
                "wheel_tire_friction":[w.tire_friction for w in wheels]}
    finally:
        actor.destroy()


def validation_profile(sha, inventory, client, effective, vehicle, step, discovery_seconds):
    return {"xodr_sha256":sha,"shoulder_lanes":inventory["shoulder_lanes"],
             "carla_server":client.get_server_version(),"carla_client":client.get_client_version(),
             "generation_parameters":effective,"vehicle":vehicle,
             "step_s":step,"weather":"ClearNoon","recovery":False,
             "traffic_manager":{"synchronous":True,"auto_lane_change":False,"target_speed_kmh":None},
             "trial_duration_s":discovery_seconds,"post_fall_seconds":2.0,
             "detector":{"drop_m":0.75,"downward_m_s":1.0,"frames":3},
             "observation":{"lost_lane_frames":5,"position_required":True,"fall_attribution_s":4.0}}


def restore_evidence(edges, prior):
    if set(prior["edges"]) != set(edges):
        raise ValueError("Stored directed topology differs from this map")
    for key, edge in prior["edges"].items():
        edges[key]["observations"] = edge["observations"]
        edges[key]["status"] = classification(edges[key])


def spawn_assessment(inventory, args):
    edges = inventory["edges"]
    blocked = {key for key, edge in edges.items() if edge["status"] == PROBLEM}
    reference = nearby_shared_start(inventory, blocked, allowed_edges(edges, "exploration"))
    return assess_network(inventory["lanes"], edges, args.spawn_capacity, reference)


def run(args, folder):
    import carla

    data=args.xodr.read_bytes()
    text=data.decode("utf-8")
    sha=hashlib.sha256(data).hexdigest()
    prior = json.loads(args.reuse.read_text()) if args.reuse else None
    if prior is not None and (prior.get("rule_version") != RULE_VERSION
                              or prior.get("profile", {}).get("xodr_sha256") != sha):
        raise ValueError("Stored validation uses a different XODR or rule version")
    root=ET.fromstring(data)
    local=carla.Map("offline_analysis",text)
    waypoints=Waypoints(local)
    inventory=static_inventory(root,waypoints.topology)
    for edge in inventory["edges"].values():
        a,b=(waypoints.buckets[k] for k in (edge["source"],edge["target"]))
        delta=math.remainder(b[-1].transform.rotation.yaw-a[-1].transform.rotation.yaw,360)
        edge.update(approx_heading_change_deg=delta, turnaround_candidate=abs(delta)>=135)
    inventory["network"] = graph_statistics(inventory["lanes"],inventory["edges"])
    inventory["source"] = {"path":str(args.xodr.resolve()),"sha256":sha}
    write_manifest(folder/"static.json",inventory)
    if args.analyze_only:
        if args.auto_spawn:
            require_compatible(prior, prior["profile"])
            restore_evidence(inventory["edges"], prior)
            assessment = spawn_assessment(inventory, args)
            assessment["source"] = inventory["source"]
            assessment["profile_checked_against_live_server"] = False
            assessment["selected_by_seed"] = {
                seed: choose_spawn(assessment["candidates"], seed) for seed in args.random_seeds}
            write_manifest(folder/"spawn_assessment.json", assessment)
        return
    parameters=carla.OpendriveGenerationParameters(**CARLA_PARAMETERS)
    effective={**CARLA_PARAMETERS,
               "enable_pedestrian_navigation":getattr(parameters,"enable_pedestrian_navigation",None)}
    def load():
        client,world=wait_for_world(carla,args.host,args.port,args.ready_timeout)
        if world.get_settings().synchronous_mode or world.get_actors().filter("vehicle.*"):
            raise RuntimeError("Refusing to replace a world with active vehicles or a ticking client")
        client.set_timeout(60.0)
        return client,client.generate_opendrive_world(text,parameters)
    client,world=load()
    vehicle=inspect_vehicle(world,world.get_blueprint_library().find(args.vehicle))
    navigation_world_id = world.id if not args.budget else None
    profile = validation_profile(sha, inventory, client, effective, vehicle, args.step, args.seconds)
    document={"rule_version":RULE_VERSION,"profile":profile,"profile_sha256":profile_key(profile),
              "input_path":str(args.xodr.resolve()),"edges":inventory["edges"],"trials":[]}
    if prior is not None:
        require_compatible(prior,profile)
        restore_evidence(document["edges"], prior)
        document["reused_from"]=str(args.reuse.resolve())
        document["reused_trials"]=len(prior.get("trials",[]))

    def trial(name, start, goal, seed, routing=None, exclude=(), intent=None, spawn_selection=None):
        nonlocal navigation_world_id
        target=folder/name
        target.mkdir()
        if args.iterative_trials:
            write_manifest(folder/"active_trial.json", {"name": name, "seed": seed, "spawn": start})
        report={"name":name,"seed":seed,"spawn_lane":start,"requested_goal":goal,
                "xodr_sha256":sha,"profile_sha256":document["profile_sha256"],
                "intended_lanes":intent,"status":"in_progress"}
        navigation_duration = args.navigation_seconds or args.seconds
        try:
            if routing is None or args.fresh_navigation_world:
                client,world=load()
                report["world_lifecycle"]="fresh_xodr"
            else:
                # Navigation always uses a dedicated world with identical input.
                # Reuse it across runs to avoid accumulating generated meshes.
                if navigation_world_id is None:
                    client,world=load()
                    navigation_world_id = world.id
                else:
                    client,world=wait_for_world(carla,args.host,args.port,args.ready_timeout)
                if world.id != navigation_world_id:
                    raise RuntimeError("The dedicated navigation world was replaced")
                client.set_timeout(60.0)
                report["world_lifecycle"]="shared_navigation_xodr"
            report["world_id"]=world.id
            report["readback_sha256"]=hashlib.sha256(world.get_map().to_opendrive().encode()).hexdigest()
            report["server_spawn_count"]=len(world.get_map().get_spawn_points())
            carla_map = world.get_map()
            if spawn_selection:
                waypoint = carla_map.get_waypoint_xodr(*start)
                if lane_id(waypoint) != spawn_selection:
                    raise ValueError("Server could not resolve the selected lane and station")
            cfg=SimpleNamespace(client=client,tm_port=args.tm_port,step=args.step,seed=seed,
                 vehicle=args.vehicle,path_json=None,spawn_lane=start,start=None,spawn_index=0,
                 goal=goal,plan_goal=bool(goal),avoid=[],route_distance=160,raster=None,probe=[],
                 tm_target_kmh=args.auto_spawn_speed if spawn_selection else None,tm_turn=None,
                 shutdown_tm_after_run=bool(spawn_selection and args.reset_navigation_tm),
                 limit_post_fall=bool(args.iterative_trials),
                 seconds=navigation_duration if routing is not None else args.seconds,
                 post_fall_seconds=2,
                 min_drop=.75,min_downward_speed=1,fall_frames=3)
            record_drive(carla,world,carla_map,cfg,target,report,routing=routing)
            report["status"]="completed"
        except (ValueError,RuntimeError) as error:
            report.update(status="failed",error=str(error))
        write_manifest(target/"diagnosis.json",report)
        frames=target/"frames.jsonl"
        fields = ("position", "frame", "elapsed_s", "exact_driving", "reference_waypoint",
                  "lateral_offset_m", "speed_m_s")
        with frames.open() if frames.exists() else nullcontext([]) as stream:
            rows=[{key: row[key] for key in fields} for row in map(json.loads, stream)]
        result=summarise_drive(rows,report,document["edges"],exclude)
        summary={"name":name,"start":start,"goal":goal,"seed":seed,"status":report["status"],
                 "error":report.get("error"),"intended_lanes":intent,
                 "planned_lanes":report.get("planned_lanes"),"path_windows":report.get("path_windows",[]),
                 "intent_api_error_count":report.get("intent_api_error_count",0),
                 **result}
        if spawn_selection:
            summary["driving_duration_s"] = (result["fall"]["elapsed_s"] if result["fall"]
                                              else result["duration_s"])
            positions = [row["position"] for row in rows if row["position"] is not None
                         and row["elapsed_s"] <= summary["driving_duration_s"]]
            summary["spawn_selection"] = spawn_selection
            summary["navigation_acceptance"] = assess_navigation(
                summary, navigation_duration, args.step, args.min_drive_distance)
            if args.iterative_trials:
                summary["attribution"] = fall_attribution(summary, rows, document["edges"])
                summary["pose_signature"] = trajectory_signature(rows)
                if summary["deviation_s"] is not None or summary["lane_loss_s"] is not None:
                    summary["navigation_acceptance"]["reasons"].append("relevant_lane_departure")
                    summary["navigation_acceptance"]["success"] = False
                if args.frozen_checkpoint and not complete_recording(rows, navigation_duration, args.step):
                    summary["navigation_acceptance"]["reasons"].append("incomplete_recording")
                    summary["navigation_acceptance"]["success"] = False
            if positions:
                summary["start_xy_m"] = positions[0][:2]
                summary["end_xy_m"] = positions[-1][:2]
                summary["xy_bounds_m"] = [[min(p[i] for p in positions), max(p[i] for p in positions)]
                                           for i in range(2)]
        document["trials"].append(summary)
        if routing is not None and not args.iterative_trials:
            write_manifest(folder/"validation.json",document)
        print(name,summary["status"],"goal",result["goal_reached"],"fall",bool(result["fall"]),flush=True)
        return result

    candidates=test_order(inventory["lanes"],document["edges"],args.seed)
    pending=[key for key in candidates if len(document["edges"][key]["observations"]) == 1
             and any(o["metrics"]["fall"] or o["success"] for o in document["edges"][key]["observations"])]
    for index in range(args.budget):
        if pending:
            key=pending.pop(0)
        else:
            while candidates and document["edges"][candidates[0]]["observations"]:
                candidates.pop(0)
            if not candidates:
                break
            key=candidates.pop(0)
        start,goal,path=choose_test(key,inventory)
        result=trial(f"discovery_{index:03}",start,goal,args.seed,intent=path)
        conditions={"trial":f"discovery_{index:03}","result_directory":str(folder.resolve()),
                    "start":start,"goal":goal,"seed":args.seed,
                    "intended_lanes":path,"profile_sha256":document["profile_sha256"]}
        evidence=observation(key,result,conditions)
        edge=document["edges"][key]
        edge["observations"].append(evidence)
        edge["status"]=classification(edge)
        if (result["fall"] or evidence["success"]) and len(edge["observations"])==1:
            pending.append(key)
        write_manifest(folder/"validation.json",document)

    edges=document["edges"]
    excluded={key for key,edge in edges.items() if edge["status"]==PROBLEM}
    document["coverage"]={"edges":len(edges),"targeted":sum(bool(e["observations"]) for e in edges.values()),
        "observed":len({item["id"] for e in edges.values() for o in e["observations"]
                        for item in o["metrics"]["observed_transitions"]}),
        "statuses":{state:sum(e["status"]==state for e in edges.values())
                    for state in sorted({e["status"] for e in edges.values()})}}
    policies={mode:allowed_edges(edges,mode) for mode in ("baseline","exploration","conservative")}
    document["network"]={mode:graph_statistics(inventory["lanes"],policy)
                         for mode,policy in policies.items()}
    document["lane_sections"]=section_evidence(inventory["lanes"],edges)
    document["requested_budgets"]={"discovery_trials":args.budget,"seeds_per_mode":args.random_seeds,
                                   "navigation_duration_s":args.navigation_seconds or args.seconds}
    document["navigation_world_lifecycle"]=("fresh_xodr_per_trial" if args.fresh_navigation_world
                                             else "shared_xodr_retick_and_reseed_per_trial")
    document["navigation_starts"]={}
    if args.iterative_trials:
        run_iterations(args, folder, inventory, document, waypoints, trial)
        return
    if args.auto_spawn:
        assessment = spawn_assessment(inventory, args)
        document["auto_spawn_acceptance"] = {
            "minimum_distance_m": args.min_drive_distance, "duration_s": args.navigation_seconds or args.seconds,
            "target_speed_kmh": args.auto_spawn_speed, "seeds": args.random_seeds,
            "required_observed_transitions": 1,
        }
        document["reset_navigation_tm_between_trials"] = args.reset_navigation_tm
        selected = [choose_spawn(assessment["candidates"], seed) for seed in args.random_seeds]
        assessment["selected_by_seed"] = dict(zip(args.random_seeds, selected))
        assessment["source"] = inventory["source"]
        assessment["profile_checked_against_live_server"] = True
        write_manifest(folder/"spawn_assessment.json", assessment)
        write_manifest(folder/"validation.json",document)
        for index, (seed, selection) in enumerate(zip(args.random_seeds, selected)):
            if selection is None:
                document["trials"].append({"name": f"auto_{index}", "seed": seed,
                                           "status": "no_eligible_spawn"})
                write_manifest(folder/"validation.json",document)
                continue
            start = assessment["candidates"][selection]["spawn"]
            controller = RandomWindows(waypoints, policies["exploration"], excluded, seed)
            trial(f"auto_{index}", start, None, seed, controller, excluded, spawn_selection=selection)
        return
    common=nearby_shared_start(inventory,excluded,policies["exploration"])
    if common and args.random_seeds:
        start=driving_start(common,inventory["lanes"][common],8)
        document["navigation_starts"]["shared"]=start
        for mode,policy in policies.items():
            document["network"][mode]["reachable_from_shared_start"]=len(reachable_from(common,policy))
        for index,seed in enumerate(args.random_seeds):
            for mode,policy in policies.items():
                navigation=RandomWindows(waypoints,policy,excluded if mode!="baseline" else (),seed)
                trial(f"{mode}_{index}",start,None,seed,navigation,excluded)
        if args.branch_comparison:
            successor_counts = defaultdict(int)
            for edge in policies["exploration"].values():
                successor_counts[edge["source"]] += 1
            branches = [lane for lane,count in successor_counts.items()
                        if count >= 2 and inventory["lanes"][lane]["spawn_candidate"]]
            if branches:
                branching = min(branches,key=lambda lane:(-successor_counts[lane],lane))
                start = driving_start(branching,inventory["lanes"][branching],8)
                document["navigation_starts"]["branching"] = start
                for index,seed in enumerate(args.random_seeds):
                    for mode in ("baseline","exploration"):
                        navigation=RandomWindows(waypoints,policies[mode],excluded if mode!="baseline" else (),seed)
                        trial(f"branch_{mode}_{index}",start,None,seed,navigation,excluded)
    write_manifest(folder/"validation.json",document)


def run_iterations(args, folder, inventory, document, waypoints, trial):
    edges = document["edges"]
    iterations = document["iterations"] = []
    limits = {"min_starts": 5, "min_reach": 20, "min_branches": 2}
    document["iteration_limits"] = {
        **limits, "trials": args.iterative_trials, "repeat_per_site": args.replays_per_site,
        "minimum_success_seeds": 2, "simulation_seconds": args.navigation_seconds,
        "minimum_distance_m": args.min_drive_distance, "target_speed_kmh": args.auto_spawn_speed,
        "seeds": args.random_seeds,
    }
    document["frozen_checkpoint"] = args.frozen_checkpoint
    seeds = iter(args.random_seeds)
    repeat_counts = defaultdict(int)
    repeat = None
    trajectory_signatures = set()
    reason = "trial_budget_exhausted"
    started = time.monotonic()
    initial = spawn_assessment(inventory, args)
    document["initial_iteration_network"] = network_snapshot(initial)
    write_manifest(folder/"validation.json", document)
    for index in range(args.iterative_trials):
        assessment = spawn_assessment(inventory, args)
        before = network_snapshot(assessment)
        stopped = stop_reason(before, **limits)
        if stopped:
            reason = stopped
            break
        if repeat and repeat["excluded"] == before["excluded"] and repeat["selection"] in before["eligible_starts"]:
            seed, selection, site = repeat["seed"], repeat["selection"], repeat["site"]
            repeat_counts[site] += 1
            repeated = True
        else:
            seed = next(seeds, None)
            if seed is None:
                reason = "seed_budget_exhausted"
                break
            selection = choose_spawn(assessment["candidates"], seed)
            site = None
            repeated = False
        repeat = None
        start = assessment["candidates"][selection]["spawn"]
        allowed = allowed_edges(edges, "exploration")
        name = f"iteration_{index:03}"
        controller = RandomWindows(waypoints, allowed, before["excluded"], seed,
                                   poll_intent=not args.skip_intent_probe)
        trial(name, start, None, seed, controller, before["excluded"], spawn_selection=selection)
        summary = document["trials"][-1]
        diagnosis = summary["attribution"]
        conditions = {
            "iteration_id": str((folder/name).resolve()), "trial": name, "seed": seed,
            "start": start, "profile_sha256": document["profile_sha256"],
            "repeat_group": profile_key({"seed": seed, "start": start, "exclusions": before["excluded"],
                                         "speed": args.auto_spawn_speed, "horizon": args.navigation_seconds,
                                         "reset_tm": args.reset_navigation_tm,
                                         "profile": document["profile_sha256"]}),
        }
        change = None if args.frozen_checkpoint else update_edges(edges, diagnosis, conditions, summary)
        after = network_snapshot(spawn_assessment(inventory, args))
        observed = tuple(lane for lane, _ in summary["lanes"])
        if observed:
            trajectory_signatures.add(observed)
        iterations.append({
            "trial": name, "seed": seed, "spawn": selection, "repeat_of_site": site,
            "network_before": before, "network_after": after, "edge_change": change,
            "attribution": diagnosis, "acceptance": summary["navigation_acceptance"],
            "observed_roads": sorted({int(lane.split(":")[0]) for lane in observed}),
            "unique_lane_sequences": len(trajectory_signatures),
            "pose_signature": summary["pose_signature"], "elapsed_wall_s": time.monotonic()-started,
        })
        document["iteration_outcome"] = outcomes(iterations, 2)
        write_manifest(folder/"validation.json", document)
        (folder/"active_trial.json").unlink()
        if not args.frozen_checkpoint and document["iteration_outcome"]["qualified"]:
            reason = "qualified"
            break
        if summary["status"] != "completed":
            reason = "technical_failure"
            break
        if args.frozen_checkpoint:
            continue
        candidate = replay_key(diagnosis)
        if summary["navigation_acceptance"]["success"] and not repeated:
            candidate = "successful_seed:" + str(seed)
        if (candidate and not repeated and repeat_counts[candidate] < args.replays_per_site
                and before["excluded"] == after["excluded"]):
            repeat = {"seed": seed, "selection": selection, "site": candidate, "excluded": after["excluded"]}
    document["iteration_stop"] = reason
    document["iteration_outcome"] = outcomes(iterations, 2)
    document["final_iteration_network"] = network_snapshot(spawn_assessment(inventory, args))
    write_manifest(folder/"validation.json", document)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xodr",type=Path)
    parser.add_argument("--results",type=Path,default=Path("results"))
    parser.add_argument("--analyze-only",action="store_true")
    parser.add_argument("--reuse",type=Path)
    parser.add_argument("--budget",type=int,default=12)
    parser.add_argument("--random-seeds",type=int,nargs="*",default=[])
    parser.add_argument("--branch-comparison",action="store_true",
                        help="Also compare baseline/exploration at a common branching lane")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--vehicle",default="vehicle.tesla.model3")
    parser.add_argument("--seconds",type=float,default=12)
    parser.add_argument("--navigation-seconds",type=float,
                        help="Override the navigation horizon without changing the discovery profile")
    parser.add_argument("--fresh-navigation-world",action="store_true",
                        help="Reload the same XODR before each navigation trial for an isolation control")
    parser.add_argument("--auto-spawn", action="store_true",
                        help="Use seeded, graph-assessed starts for exploration trials")
    parser.add_argument("--spawn-capacity", type=float, default=500,
                        help="Minimum available station distance before a graph sink, in metres")
    parser.add_argument("--min-drive-distance", type=float, default=300,
                        help="Minimum observed distance for a successful automatic drive, in metres")
    parser.add_argument("--auto-spawn-speed", type=float, default=30,
                        help="Traffic Manager target speed in km/h for automatic-start drives")
    parser.add_argument("--reset-navigation-tm", action="store_true",
                        help="Shut down the dedicated Traffic Manager after each automatic-start trial")
    parser.add_argument("--iterative-trials", type=int, default=0,
                        help="Bounded closed-loop trials on a dedicated, externally supervised server")
    parser.add_argument("--replays-per-site", type=int, default=1)
    parser.add_argument("--frozen-checkpoint", action="store_true",
                        help="Measure the given seeds without updates or automatic replays")
    parser.add_argument("--diagnose-frame-stall", action="store_true")
    parser.add_argument("--skip-intent-probe", action="store_true")
    parser.add_argument("--step",type=float,default=.05)
    parser.add_argument("--host",default="127.0.0.1")
    parser.add_argument("--port",type=int,default=2000)
    parser.add_argument("--tm-port",type=int,default=8017)
    parser.add_argument("--ready-timeout",type=float,default=70)
    args=parser.parse_args()
    if args.frozen_checkpoint and not (args.reuse and args.iterative_trials):
        parser.error("Frozen validation requires reuse and bounded iterative trials")
    if args.skip_intent_probe and not (args.diagnose_frame_stall and args.frozen_checkpoint):
        parser.error("Skipping intent polling is reserved for frozen stall diagnosis")
    if args.diagnose_frame_stall:
        faulthandler.register(signal.SIGUSR1, all_threads=True)
    if (not 0<=args.budget<=100 or not 1<=args.seconds<=120 or not .01<=args.step<=.1
            or not 1<=args.ready_timeout<=180 or len(args.random_seeds)>24
            or args.navigation_seconds is not None and not 1<=args.navigation_seconds<=120):
        parser.error("trial budget, durations or seeds exceed diagnostic limits")
    if args.auto_spawn and ((not args.reuse and not args.iterative_trials) or args.branch_comparison
            or not 0 < args.min_drive_distance <= args.spawn_capacity < math.inf
            or not 0 < args.auto_spawn_speed <= 120):
        parser.error("Automatic starts require compatible reuse, valid distances and speed, and no branch comparison")
    if args.reset_navigation_tm and not (args.auto_spawn and args.fresh_navigation_world):
        parser.error("Traffic Manager reset requires automatic starts and a fresh dedicated navigation world")
    if args.iterative_trials and (not 1 <= args.iterative_trials <= 16 or not args.auto_spawn
            or not args.fresh_navigation_world or args.budget or args.analyze_only
            or not args.random_seeds or not 0 <= args.replays_per_site <= 2
            or not args.navigation_seconds or args.navigation_seconds < 60 or args.min_drive_distance < 300):
        parser.error("Iterative trials require a bounded automatic-start batch with a fresh world and 60 s / 300 m")
    args.results.mkdir(parents=True,exist_ok=True)
    folder=Path(tempfile.mkdtemp(prefix="wp26_validation_",dir=args.results))
    print("Result dir:",folder,flush=True)
    try:
        run(args,folder)
    except (RuntimeError,ValueError,OSError) as error:
        print(f"Validation stopped: {error}",file=sys.stderr)
        return 1
    return 0


if __name__=="__main__":
    sys.exit(main())
