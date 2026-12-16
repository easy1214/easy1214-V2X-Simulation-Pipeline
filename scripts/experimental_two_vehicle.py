"""Plan and run a bounded two-vehicle mobility experiment on a validated map."""

import argparse
from contextlib import ExitStack
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import queue
import random
import tempfile
import time
import xml.etree.ElementTree as ET

from diagnose_carla_map import FallDetector, relative_position, wait_for_world, waypoint_data, write_row, xyz
from experimental_iterative_validation import complete_recording, trajectory_signature
from experimental_map_validation import (allowed_edges, edge_id, lane_id, require_compatible,
                                        static_inventory, summarise_drive, sustained)
from experimental_spawn_selection import assess_navigation, choose_spawn
from map_manifest import CARLA_PARAMETERS, write_manifest
from run_experimental_map_validation import (RandomWindows, Waypoints, inspect_vehicle,
                                             restore_evidence, spawn_assessment, validation_profile)
from validate_transfer_world import compare_readback


STEP = .05
SECONDS = 60
SPEED_KMH = 30
MIN_DISTANCE = 300
MIN_SPAWN_DISTANCE = 60
LOW_INTERACTION_DISTANCE = 25
STALL_FRAMES = 200
NEAR_DISTANCE = 20


def read_json(path):
    return json.loads(path.read_text())


def read_frames(path):
    with path.open() as stream:
        return list(map(json.loads, stream))


def load_plan_inputs(xodr, checkpoint):
    import carla

    raw = xodr.read_bytes()
    text = raw.decode("utf-8")
    sha = hashlib.sha256(raw).hexdigest()
    prior = read_json(checkpoint)
    if prior["profile"]["xodr_sha256"] != sha:
        raise ValueError("The XODR hash does not match the checkpoint")
    require_compatible(prior, prior["profile"])
    waypoints = Waypoints(carla.Map("pilot_reference", text))
    inventory = static_inventory(ET.fromstring(raw), waypoints.topology)
    restore_evidence(inventory["edges"], prior)
    return text, sha, prior, waypoints, inventory


def spawn_clear(positions, radii, minimum):
    if len(positions) != len(radii):
        raise ValueError("A footprint is required for every vehicle")
    return all(math.dist(a[:2], b[:2]) >= max(minimum, ra + rb + 1.0)
               for (a, ra), (b, rb) in combinations(zip(positions, radii), 2))


def plan_pairs(references, selection_seed):
    groups = {"A": [], "B": []}
    for a, b in combinations(sorted(references), 2):
        one, two = references[a], references[b]
        if one["start"] == two["start"]:
            continue
        d = [math.dist(x, y) for x, y in zip(one["positions"], two["positions"], strict=True)]
        if d[0] < MIN_SPAWN_DISTANCE:
            continue
        common = sorted(set(one["roads"]) & set(two["roads"]))
        kind = "A" if min(d) >= LOW_INTERACTION_DISTANCE else "B"
        groups[kind].append({"seeds": [a, b], "reference_initial_distance_m": d[0],
                             "reference_min_distance_m": min(d),
                             "reference_closest_elapsed_s": d.index(min(d))*STEP,
                             "reference_shared_roads": common})
    rng = random.Random(selection_seed)
    scenarios = []
    for kind, pairs in groups.items():
        rng.shuffle(pairs)
        scenarios += [dict(pair, type=kind, id=f"{kind}{index+1}") for index, pair in enumerate(pairs)]
    return scenarios[:6]


def stop_intervals(rows):
    """Report observable stops and whether motion resumed within the recorded horizon."""
    intervals = []
    first = None
    for i, row in enumerate(rows):
        if row.get("position") is not None and row["speed_m_s"] < .25:
            first = i if first is None else first
        elif first is not None:
            if i-first >= STALL_FRAMES:
                intervals.append({"start_s": rows[first]["elapsed_s"], "frames": i-first,
                                  "resumed": row["position"] is not None})
            first = None
    if first is not None and len(rows)-first >= STALL_FRAMES:
        intervals.append({"start_s": rows[first]["elapsed_s"], "frames": len(rows)-first, "resumed": False})
    return intervals


def encounter(one, two):
    candidates = []
    for a, b in zip(one, two, strict=True):
        u, v = a["velocity"][:2], b["velocity"][:2]
        speed = math.hypot(*u)*math.hypot(*v)
        distance = math.dist(a["position"], b["position"])
        if min(math.hypot(*u), math.hypot(*v)) < 2 or distance > 25:
            continue
        cosine = sum(x*y for x,y in zip(u,v))/speed
        left,right = lane_id(a["exact_driving"]),lane_id(b["exact_driving"])
        if left is None or right is None:
            continue
        if left == right and cosine > .85:
            kind = "following_candidate"
        elif left != right and -.85 <= cosine <= .85:
            kind = "crossing_candidate"
        elif left != right and cosine < -.85:
            kind = "opposing_candidate"
        else:
            continue
        candidates.append({"kind":kind,"distance_m":distance,"time_s":a["elapsed_s"],
                           "heading_cosine":cosine,"lanes":[left,right],
                           "speed_m_s":[a["speed_m_s"],b["speed_m_s"]]})
    return min(candidates, key=lambda e:e["distance_m"], default=None)


def plan_expansion(references, seed):
    pairs, fleets = [], []
    rng = random.Random(seed)
    for count, options in ((2, pairs), (4, fleets)):
        for keys in combinations(sorted(references), count):
            refs = [references[key] for key in keys]
            if not spawn_clear([r["positions"][0] for r in refs], [0]*count, MIN_SPAWN_DISTANCE):
                continue
            if count == 2:
                if any(r["stops"] or r["terminal_stall"] or not r["navigation_pass"] for r in refs):
                    continue
                interaction = encounter(*(r["rows"] for r in refs))
                if interaction is None:
                    continue
                options.append({"seeds":keys,"encounter":interaction})
            else:
                separation = min(math.dist(a["positions"][0], b["positions"][0])
                                 for a,b in combinations(refs,2))
                options.append({"seeds":keys,"initial_minimum_m":separation,
                                "references_with_long_stops":sum(bool(r["stops"]) for r in refs)})
        rng.shuffle(options)
    pairs.sort(key=lambda r:r["encounter"]["distance_m"])
    fleets.sort(key=lambda r:(r["references_with_long_stops"],-r["initial_minimum_m"]))
    return ([dict(s,id=f"I{i+1}",type="interaction") for i,s in enumerate(pairs[:3])]
            + [dict(s,id=f"F{i+1}",type="fleet") for i,s in enumerate(fleets[:4])])


def prepare(xodr, checkpoint, reference_paths, selection_seed, *, expansion=False):
    _, sha, prior, _, inventory = load_plan_inputs(xodr, checkpoint)
    assessment = spawn_assessment(inventory, argparse.Namespace(spawn_capacity=500))
    excluded = assessment["excluded_experimental_edges"]
    references = {}
    for path in reference_paths:
        doc = read_json(path.parent/"validation.json")
        require_compatible(doc, prior["profile"])
        trial = next(item for item in doc["trials"] if item["name"] == path.name)
        iteration = next(item for item in doc["iterations"] if item["trial"] == path.name)
        non_navigation_reasons = set(iteration["acceptance"]["reasons"]) - {"no_observed_continuation"}
        if ((non_navigation_reasons or not expansion and not iteration["acceptance"]["success"])
                or iteration["network_before"]["excluded"] != excluded):
            raise ValueError(f"{path} lacks a successful matched reference")
        seed = trial["seed"]
        selected = choose_spawn(assessment["candidates"], seed)
        if selected != trial["spawn_selection"] or assessment["candidates"][selected]["spawn"] != trial["start"]:
            raise ValueError(f"{path} spawn differs from automatic selection")
        rows = read_frames(path/"frames.jsonl")
        if not complete_recording(rows, SECONDS, STEP):
            raise ValueError(f"{path} has incomplete frames")
        references[seed] = {"start": trial["start"], "lane": selected, "path": str(path.resolve()),
                            "positions": [row["position"] for row in rows],
                            "rows": rows, "stops": stop_intervals(rows), "terminal_stall": trial["stuck"],
                            "navigation_pass": iteration["acceptance"]["success"],
                            "roads": sorted({int(lane.split(":")[0]) for lane, _ in trial["lanes"]})}
    scenarios = (plan_expansion if expansion else plan_pairs)(references, selection_seed)
    if not expansion and {s["type"] for s in scenarios} != {"A", "B"}:
        raise ValueError("Both separated and potential-interaction pairs are required")
    return {"xodr_sha256": sha, "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "profile_sha256": prior["profile_sha256"], "excluded": excluded,
            "selection_seed": selection_seed, "criteria": {"seconds": SECONDS, "step_s": STEP,
                "minimum_distance_m": MIN_DISTANCE, "minimum_spawn_distance_m": MIN_SPAWN_DISTANCE,
                "stall_seconds_below_0_25_m_s": STALL_FRAMES*STEP,
                "near_distance_m": NEAR_DISTANCE, "maximum_regular": 4 if expansion else 6, "maximum_interaction": 3 if expansion else 0, "maximum_repeats": 2},
            "expansion": expansion, "scenarios": scenarios, "references": {seed: {k: v for k, v in ref.items() if k not in ("positions", "rows")}
                                                  for seed, ref in references.items()}}


def evaluate_observation(actor, snapshot, carla_map, detector, lane_type, frame, elapsed):
    base = {"frame": frame, "elapsed_s": elapsed, "position": None, "orientation_deg": None,
            "velocity": None, "speed_m_s": None, "exact_driving": None, "reference_waypoint": None,
            "lateral_offset_m": None, "road_relative_height_m": None,
            "status": "actor_missing", "valid": False, "control": None}
    state = snapshot.find(actor.id)
    if state is None:
        detector.observe(None, None)
        return base, None
    transform = state.get_transform()
    position, velocity = xyz(transform.location), xyz(state.get_velocity())
    orientation = [transform.rotation.pitch, transform.rotation.yaw, transform.rotation.roll]
    if not all(map(math.isfinite, position + velocity + orientation)):
        detector.observe(None, None)
        return dict(base, status="invalid_kinematics"), None
    exact = carla_map.get_waypoint(transform.location, False, lane_type)
    ref = exact or carla_map.get_waypoint(transform.location, True, lane_type)
    reference = waypoint_data(ref)
    offset, height = relative_position(position, reference["position"] if reference else None,
                                       ref.transform.rotation.yaw if ref else 0)
    status = detector.observe(height, velocity[2])
    control = actor.get_control()
    return dict(base, position=position, orientation_deg=orientation, velocity=velocity,
                speed_m_s=math.hypot(*velocity), exact_driving=waypoint_data(exact),
                reference_waypoint=reference, lateral_offset_m=offset, road_relative_height_m=height,
                status=status, valid=True, control={"throttle": control.throttle, "brake": control.brake,
                                                    "steer": control.steer}), exact


def shared_frame(world_id, snapshot, elapsed, vehicles, expected_ids=None):
    ids = [row["vehicle_id"] for row in vehicles]
    actor_ids = [row["actor_id"] for row in vehicles]
    if (len(vehicles) < 2 or len(set(ids)) != len(vehicles) or len(set(actor_ids)) != len(vehicles)
            or expected_ids is not None and set(ids) != set(expected_ids)
            or any(row["frame"] != snapshot.frame or row["elapsed_s"] != elapsed for row in vehicles)):
        raise ValueError("Frame must contain all distinct actors and scenario IDs from the same snapshot")
    pairs = [{"vehicle_ids": [a["vehicle_id"], b["vehicle_id"]],
              "distance_3d_m": math.dist(a["position"],b["position"]) if a["valid"] and b["valid"] else None}
             for a,b in combinations(sorted(vehicles,key=lambda row:row["vehicle_id"]),2)]
    return {"world_id": world_id, "frame": snapshot.frame, "elapsed_s": elapsed,
            "simulation_time_s": snapshot.timestamp.elapsed_seconds, "vehicles": vehicles,
            "schema_version": 2, "pairs": pairs,
            "distance_3d_m": pairs[0]["distance_3d_m"] if len(pairs) == 1 else None}


def cleanup_actor(actor, tm, *, sensor=False):
    try:
        if sensor:
            actor.stop()
        else:
            actor.set_autopilot(False, tm.get_port())
    finally:
        actor.destroy()


def cleanup_tm(tm):
    try:
        tm.set_synchronous_mode(False)
    finally:
        tm.shut_down()


def drive(carla, client, world, carla_map, blueprint, starts, controllers, tm_seed, directory, report):
    previous = world.get_settings()
    weather = world.get_weather()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = STEP
    reports = report["vehicles"]
    events = queue.SimpleQueue()
    try:
        with ExitStack() as cleanup:
            cleanup.callback(world.apply_settings, previous)
            cleanup.callback(world.set_weather, weather)
            world.apply_settings(settings)
            world.set_weather(carla.WeatherParameters.ClearNoon)
            tm = client.get_trafficmanager(8017)
            cleanup.callback(cleanup_tm, tm)
            tm.set_synchronous_mode(True)
            tm.set_random_device_seed(tm_seed)
            actors = {}
            detectors = {}
            for vehicle_id, waypoint in starts.items():
                controller = controllers[vehicle_id]
                if not controller.prepare(waypoint, reports[vehicle_id]):
                    report["finish_reason"] = "no_allowed_spawn_continuation"
                    return
            for vehicle_id, waypoint in starts.items():
                transform = waypoint.transform
                transform.location.z += .35
                blueprint.set_attribute("role_name", f"pilot_{vehicle_id}")
                actor = world.spawn_actor(blueprint, transform)
                cleanup.callback(cleanup_actor, actor, tm)
                actors[vehicle_id] = actor
                reports[vehicle_id]["actor_id"] = actor.id
                detectors[vehicle_id] = FallDetector(.75, 1, 3)
                sensor = world.spawn_actor(world.get_blueprint_library().find("sensor.other.collision"),
                                           carla.Transform(), attach_to=actor)
                cleanup.callback(cleanup_actor, sensor, tm, sensor=True)
                def on_collision(event, key=vehicle_id):
                    events.put({"vehicle_id": key, "frame": event.frame, "other_actor_id": event.other_actor.id,
                                "other_actor_type": event.other_actor.type_id,
                                "impulse": xyz(event.normal_impulse)})
                sensor.listen(on_collision)
                actor.set_autopilot(True, tm.get_port())
                tm.auto_lane_change(actor, False)
                tm.set_desired_speed(actor, SPEED_KMH)
                controllers[vehicle_id].begin(tm, actor)
            with (directory/"frames.jsonl").open("w") as stream:
                started = None
                for _ in range(round(SECONDS/STEP)):
                    frame = world.tick(10)
                    snapshot = world.get_snapshot()
                    if snapshot.frame != frame:
                        raise RuntimeError("The shared snapshot differs from the owned tick")
                    if started is None:
                        started = snapshot.timestamp.elapsed_seconds
                    elapsed = snapshot.timestamp.elapsed_seconds - started
                    rows, exact = [], {}
                    for vehicle_id, actor in actors.items():
                        row, exact[vehicle_id] = evaluate_observation(
                            actor, snapshot, carla_map, detectors[vehicle_id], carla.LaneType.Driving, frame, elapsed)
                        row.update(vehicle_id=vehicle_id, actor_id=actor.id, vehicle_model=actor.type_id)
                        if row["status"] == "fall_detected":
                            reports[vehicle_id]["first_fall"] = {
                                "elapsed_s": elapsed, "position": row["position"],
                                "reference_waypoint": row["reference_waypoint"],
                            }
                        rows.append(row)
                    write_row(stream, shared_frame(world.id, snapshot, elapsed, rows, starts))
                    if any(row["status"] == "fall_detected" or not row["valid"] for row in rows):
                        report["finish_reason"] = "vehicle_fault"
                        break
                    for row in rows:
                        key = row["vehicle_id"]
                        controllers[key].observe(exact[key], row)
                    if any(r.get("navigation_finish") for r in reports.values()):
                        report["finish_reason"] = "no_allowed_continuation"
                        break
    finally:
        with (directory/"collisions.jsonl").open("w") as stream:
            for outcome in reports.values():
                outcome["collision_events"] = 0
            while not events.empty():
                event = events.get_nowait()
                write_row(stream, event)
                reports[event["vehicle_id"]]["collision_events"] += 1


def evaluate_trial(report, frames, edges, excluded):
    summaries = {}
    for key, details in report["vehicles"].items():
        rows = [row for frame in frames for row in frame["vehicles"] if row["vehicle_id"] == key]
        summary = summarise_drive(rows, details, edges, excluded)
        terminal_stall = summary["stuck"]
        intervals = stop_intervals(rows)
        summary["stuck"] = terminal_stall or bool(intervals)
        summary["status"] = report["status"]
        acceptance = assess_navigation(summary, SECONDS, STEP, MIN_DISTANCE)
        # A graph-recognized transition is a separate navigation gate for the pilot.
        missing_transition = "no_observed_continuation" in acceptance["reasons"]
        reasons = [reason for reason in acceptance["reasons"] if reason != "no_observed_continuation"]
        if not complete_recording(rows, SECONDS, STEP):
            reasons.append("incomplete_recording")
        if summary["lane_loss_s"] is not None or summary["deviation_s"] is not None:
            reasons.append("relevant_lane_departure")
        if report.get("finish_reason"):
            reasons.append(report["finish_reason"])
        v2x_reasons = [r for r in reasons if not (
            r == "stalled" and not terminal_stall and all(i["resumed"] for i in intervals))]
        summary.update(reasons=reasons, mobility_pass=not reasons,
                       stop_intervals=intervals, terminal_stall=terminal_stall,
                       v2x_reasons=v2x_reasons, v2x_pass=not v2x_reasons,
                       directed_transition_observed=not missing_transition,
                       pose_signature=trajectory_signature(rows))
        summaries[key] = summary
    distances = [pair["distance_3d_m"] for row in frames for pair in
                 row.get("pairs", [{"distance_3d_m": row.get("distance_3d_m")}])
                 if pair["distance_3d_m"] is not None]
    valid_frames = sum(len(row["vehicles"]) == len(summaries) and all(v["valid"] for v in row["vehicles"])
                       for row in frames)
    return {"vehicles": summaries, "common_frames": len(frames), "valid_pair_frames": valid_frames, "valid_pair_samples": len(distances),
            "v2x_pass": all(row["v2x_pass"] for row in summaries.values()),
            "minimum_distance_m": min(distances, default=None),
            "near_frames": sum(d < NEAR_DISTANCE for d in distances),
            "mobility_pass": all(row["mobility_pass"] for row in summaries.values()),
            "navigation_pass": all(row["mobility_pass"] and row["directed_transition_observed"]
                                   for row in summaries.values())}


def run_trial(args, folder):
    import carla

    plan = read_json(args.plan)
    text, sha, prior, waypoints, inventory = load_plan_inputs(args.xodr, args.checkpoint)
    if plan["checkpoint_sha256"] != hashlib.sha256(args.checkpoint.read_bytes()).hexdigest():
        raise ValueError("Frozen checkpoint changed after planning")
    scenario = next((s for s in plan["scenarios"] if s["id"] == args.case), None)
    if scenario is None:
        raise ValueError("Unknown planned scenario")
    edges = inventory["edges"]
    assessment = spawn_assessment(inventory, argparse.Namespace(spawn_capacity=500))
    if (plan["xodr_sha256"] != sha or plan["profile_sha256"] != prior["profile_sha256"]
            or plan["excluded"] != assessment["excluded_experimental_edges"]):
        raise ValueError("Pilot plan does not match current frozen inputs")
    permitted = allowed_edges(edges, "exploration")
    directory = folder/"trial"
    directory.mkdir()
    report = {"scenario": scenario, "tm_seed": plan["selection_seed"], "status": "in_progress",
              "xodr_sha256": sha, "checkpoint_sha256": plan["checkpoint_sha256"],
              "profile_sha256": prior["profile_sha256"], "excluded": plan["excluded"],
              "run_stage":"startup", "recovery":False,
              "vehicles": {f"v{index}": {"seed": seed} for index, seed in enumerate(scenario["seeds"], 1)}}
    write_manifest(directory/"diagnosis.json", report)
    write_manifest(folder/"active_trial.json", {"name": "trial", "scenario": args.case})
    begun = time.monotonic()
    try:
        client, world = wait_for_world(carla, "127.0.0.1", 2000, getattr(args,"ready_timeout",60))
        if world.get_settings().synchronous_mode or world.get_actors().filter("vehicle.*"):
            raise RuntimeError("A dedicated asynchronous CARLA world is required")
        report.update(startup_wall_s=time.monotonic()-begun,run_stage="map_load")
        write_manifest(directory/"diagnosis.json",report)
        client.set_timeout(45)
        params = carla.OpendriveGenerationParameters(**CARLA_PARAMETERS)
        world = client.generate_opendrive_world(text, params)
        carla_map = world.get_map()
        blueprint = world.get_blueprint_library().find(prior["profile"]["vehicle"]["blueprint"])
        physics = inspect_vehicle(world, blueprint)
        effective = {**CARLA_PARAMETERS,
                     "enable_pedestrian_navigation": getattr(params, "enable_pedestrian_navigation", None)}
        profile = validation_profile(sha, inventory, client, effective, physics, STEP, 10.0)
        report["profile"] = profile
        require_compatible(prior, profile)
        readback = carla_map.to_opendrive()
        report["readback_sha256"] = hashlib.sha256(readback.encode()).hexdigest()
        if getattr(args,"strict_readback",False):
            report["readback"] = compare_readback(readback,text.encode())
        report.update(map_ready_wall_s=time.monotonic()-begun,run_stage="mobility")
        write_manifest(directory/"diagnosis.json",report)
        starts, controllers = {}, {}
        for key, vehicle in report["vehicles"].items():
            seed = vehicle["seed"]
            if "spawn_by_seed" in scenario:
                selected = scenario["spawn_by_seed"][str(seed)]
                lane,start = selected["lane"],selected["start"]
                if not assessment["candidates"].get(lane,{}).get("eligible"):
                    raise ValueError("Planned spawn is no longer eligible")
            else:
                lane = choose_spawn(assessment["candidates"], seed)
                if lane is None or lane != plan["references"][str(seed)]["lane"]:
                    raise ValueError("The automatic spawn differs from the planned reference")
                start = assessment["candidates"][lane]["spawn"]
            waypoint = carla_map.get_waypoint_xodr(*start)
            if lane_id(waypoint) != lane:
                raise ValueError("The server did not resolve the selected spawn")
            vehicle.update(spawn=start, spawn_lane=lane)
            starts[key] = waypoint
            controllers[key] = RandomWindows(waypoints, permitted, plan["excluded"], seed)
        radius = math.hypot(*physics["bounds_extent_m"][:2])
        if not spawn_clear([xyz(w.transform.location) for w in starts.values()], [radius]*len(starts),
                           scenario.get("minimum_spawn_distance_m",MIN_SPAWN_DISTANCE)):
            raise ValueError("Selected spawn footprints overlap or are too close")
        drive(carla, client, world, carla_map, blueprint, starts, controllers,
              plan["selection_seed"], directory, report)
        report.update(status="completed",run_stage="completed")
    except (RuntimeError, ValueError) as error:
        report.update(status="failed", error=str(error))
    report["worker_elapsed_s"]=time.monotonic()-begun
    write_manifest(directory/"diagnosis.json", report)
    path = directory/"frames.jsonl"
    evaluation = evaluate_trial(report, read_frames(path) if path.exists() else [], edges, plan["excluded"])
    write_manifest(folder/"validation.json", {"report": report, "evaluation": evaluation})
    (folder/"active_trial.json").unlink()
    return 0 if report["status"] == "completed" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xodr", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--reference", type=Path, nargs="+")
    parser.add_argument("--selection-seed", type=int, default=26401)
    parser.add_argument("--case")
    parser.add_argument("--expansion", action="store_true")
    parser.add_argument("--results", type=Path)
    parser.add_argument("--ready-timeout",type=float,default=60)
    parser.add_argument("--strict-readback",action="store_true")
    args = parser.parse_args()
    if args.reference and not args.case:
        if args.plan.exists():
            parser.error("Choose a new plan output")
        write_manifest(args.plan, prepare(args.xodr, args.checkpoint, args.reference, args.selection_seed, expansion=args.expansion))
        return 0
    if not (args.case and args.results) or args.reference:
        parser.error("Provide reference directories for planning or a case and results directory for running")
    folder = Path(tempfile.mkdtemp(prefix="wp26_validation_", dir=args.results))
    print(folder, flush=True)
    return run_trial(args, folder)


if __name__ == "__main__":
    raise SystemExit(main())
