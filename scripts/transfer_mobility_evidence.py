"""Measured events and map-bound evidence for the frozen transfer campaign."""

from collections import Counter
from copy import deepcopy
from itertools import combinations
import math

from experimental_iterative_validation import complete_recording, fall_attribution, update_edges
from experimental_map_validation import (PASSED, PROBLEM, UNCERTAIN, UNTESTED, allowed_edges, classification,
                                         edge_id, graph_statistics, lane_id, profile_key, split_lane, summarise_drive)
from experimental_spawn_selection import adjacency, assess_network

CHECKPOINT_VERSION = 1
STOP_FRAMES = 200
STOP_SPEED = .25


def measured_transitions(rows, edges):
    """Count only adjacent exact Driving observations. Retain graph mismatches."""
    known, unknown = [], []
    for before, after in zip(rows, rows[1:]):
        if before["frame"]+1 != after["frame"]:
            continue
        a, b = [lane_id(row["exact_driving"]) if row["position"] is not None else None
                for row in (before, after)]
        if a is None or b is None or a == b:
            continue
        key = edge_id(a,b)
        (known if key in edges else unknown).append({"id":key,"time_s":after["elapsed_s"],"frame":after["frame"]})
    return known,unknown


def stops(rows, step_s=.05):
    stop_frames = math.ceil(STOP_FRAMES*.05/step_s)
    runs = []
    start = None
    for i, row in enumerate(rows):
        if row["speed_m_s"] is not None and row["speed_m_s"] < STOP_SPEED:
            if start is None:
                start = i
        elif start is not None:
            if i-start >= stop_frames:
                runs.append(dict(start_s=rows[start]["elapsed_s"],end_s=rows[i-1]["elapsed_s"],resumed=True))
            start = None
    if start is not None and len(rows)-start >= stop_frames:
        runs.append(dict(start_s=rows[start]["elapsed_s"],end_s=rows[-1]["elapsed_s"],resumed=False))
    return runs


def classify_trial(rows, collisions, report, case, plan, edges):
    # The per-frame stream survives a watchdog termination even when the final
    # worker report and the collision queue are never flushed.
    if not report.get("first_fall"):
        fall_row = next((r for r in rows if r.get("status")=="fall_detected"),None)
        if fall_row is not None:
            report = dict(report,first_fall={k:fall_row[k] for k in (
                          "frame","elapsed_s","position","reference_waypoint")})
    result = summarise_drive(rows,report,edges)
    known, unknown = measured_transitions(rows,edges)
    result.update(status=report["status"],observed_transitions=known,unmatched_transitions=unknown)
    complete = complete_recording(rows,plan["seconds"],plan["step_s"]) and all(
        r["orientation_deg"] is not None and all(map(math.isfinite,r["orientation_deg"])) for r in rows)
    # A missing Driving label alone can result from short/unmatched junction geometry.
    departures = next((r["elapsed_s"] for r in rows if r["lateral_offset_m"] is not None
                       and r["reference_waypoint"] and abs(r["lateral_offset_m"]) >
                       r["reference_waypoint"]["width"]/2+.25),None)
    stop_runs = stops(rows,plan["step_s"])
    events = []
    for name,value in (("loss_of_exact_waypoint",result["lane_loss_s"]),("first_lateral_outlier",departures),
                       ("sustained_lateral_departure",result["deviation_s"]),("vertical_fall",
                        result["fall"]["elapsed_s"] if result["fall"] else None)):
        if value is not None:
            events.append({"kind":name,"time_s":value})
    first_missing_surface = next((r["elapsed_s"] for r in rows if
        (r["raycasts"] or {}).get("vehicle_xy",{}).get("hits") == []),None)
    if first_missing_surface is not None:
        events.append({"kind":"no_vehicle_xy_ray_hit","time_s":first_missing_surface})
    elapsed_by_frame = {r["frame"]:r["elapsed_s"] for r in rows}
    for event in collisions:
        elapsed = elapsed_by_frame.get(event["frame"])
        if elapsed is None and rows:
            elapsed = event["simulation_time_s"]-rows[0]["simulation_time_s"]
        events.append({"kind":"collision","time_s":elapsed,"frame":event["frame"],
                       "other_type":event["other_actor_type"]})
    events.extend({"kind":"prolonged_stop","time_s":item["start_s"],**item} for item in stop_runs)
    if result["finish_reason"]=="no_allowed_continuation":
        events.append({"kind":"no_allowed_continuation","time_s":result["duration_s"]})
    target = any(t["id"]==case["target_edge"] for t in known)
    permitted = set(plan.get("allowed_edge_ids",edges))
    prohibited = [t for t in known if t["id"] not in permitted]
    events.extend({**t,"kind":"prohibited_transition"} for t in prohibited)
    observed_lanes = [key for key,_ in result["lanes"]]
    prefix = case["path"]
    matched = next((i for i,(wanted,actual) in enumerate(zip(prefix,observed_lanes)) if wanted!=actual),
                   min(len(prefix),len(observed_lanes)))
    physical = [name for name,flag in (
        ("fall",result["fall"]),("collision",report.get("collision_events") or collisions),
        ("sustained_lateral_departure",result["deviation_s"] is not None),
        ("prohibited_transition",prohibited),
        ("prolonged_stop",stop_runs),
        ("no_allowed_continuation",result["finish_reason"]=="no_allowed_continuation")) if flag]
    technical = report["status"]!="completed" or result["invalid_frames"] or any(
        b["frame"]!=a["frame"]+1 for a,b in zip(rows,rows[1:]))
    if technical or not complete and not physical:
        events.append({"kind":"recording_end","time_s":result["duration_s"],"error":report.get("error")})
    limitations = [name for name,failed in (
        ("incomplete",not complete),("insufficient_distance",result["distance_before_fall_m"]<plan["minimum_distance_m"]),
        ("target_not_observed",not target)) if failed]
    category = ("technical_error" if technical or not complete and not physical else
                "mobility_error" if physical else "limited" if limitations else "success")
    diagnosis = fall_attribution(result,rows,edges) if result["fall"] else {"decision":"no_fall","candidates":[]}
    if technical and result["fall"]:
        diagnosis.update(decision="inconclusive",candidate_edge=None,technical_failure=True)
    return dict(result,category=category,complete_recording=complete,frame_count=len(rows),
                target_observed=target,matched_initial_lanes=matched,physical_issues=physical,
                prohibited_transitions=prohibited,
                limitations=limitations,stops=stop_runs,attribution=diagnosis,
                events=sorted(events,key=lambda e:math.inf if e["time_s"] is None else e["time_s"]))


def empty_checkpoint(profile, inventory):
    return dict(schema_version=CHECKPOINT_VERSION,profile=profile,profile_sha256=profile_key(profile),
                attempts=[],edges=deepcopy(inventory["edges"]),section_observations={})


def require_checkpoint(checkpoint,profile):
    if (checkpoint.get("schema_version")!=CHECKPOINT_VERSION or checkpoint.get("profile")!=profile
            or checkpoint.get("profile_sha256")!=profile_key(profile)):
        raise ValueError("Incompatible mobility checkpoint")


def learn(checkpoint,attempt):
    summary = attempt["summary"]
    if summary["category"]=="technical_error":
        return
    edges = checkpoint["edges"]
    conditions = {"iteration_id":attempt["id"],"trial":attempt["id"],"repeat_group":attempt["case"]["id"],
                  "seed":attempt["case"]["seed"],"spawn":attempt["case"]["spawn"]}
    if summary["category"]=="mobility_error":
        update_edges(edges,summary["attribution"],conditions,summary)
    else:
        for key,(a,b,count) in summary["section_station_ranges"].items():
            if b-a>=1 and key in checkpoint["profile"]["lane_ids"]:
                checkpoint["section_observations"].setdefault(key,[]).append(
                    {"trial":attempt["id"],"from_s":a,"to_s":b,"frames":count})
        for key in sorted({t["id"] for t in summary["observed_transitions"]}):
            edge = edges[key]
            edge["observations"].append({"conditions":conditions,"attribution":"local_transition_observed",
                                         "success":True,"failure":False})


def finalize_status(checkpoint):
    stats = Counter()
    for edge in checkpoint["edges"].values():
        edge["status"] = classification(edge)
        observations = edge["observations"]
        success = any(o["success"] for o in observations)
        failure = any(o["failure"] for o in observations)
        state = (PROBLEM if edge["status"]==PROBLEM else UNCERTAIN if failure else PASSED if success else UNTESTED)
        edge["mobility_status"] = state
        if state==PASSED:
            edge["status"] = PASSED
        stats[state] += 1
    checkpoint["mobility_status_counts"] = dict(stats)
    checkpoint["excluded_edges"] = sorted(set(checkpoint["edges"])-set(allowed_edges(checkpoint["edges"],"exploration")))


def repeat_choices(attempts,plan):
    # Only failures with a clean attribution can make an exclusion defensible.
    repeats = plan["repeat_rules"]
    keys = set()
    flagged = []
    for a in attempts:
        diagnosis = a["summary"]["attribution"]
        key = diagnosis.get("candidate_edge")
        if a["summary"]["category"]=="mobility_error" and key and key not in keys:
            keys.add(key)
            flagged.append(a)
    good = [a for a in attempts if a["summary"]["category"]=="success"]
    return flagged[:repeats["problem_max"]]+good[:repeats["success_max"]]


def compare_rows(first,second):
    pairs = [(a,b) for a,b in zip(first,second) if all(
        row[k] is not None for row in (a,b) for k in ("position","orientation_deg","speed_m_s"))]
    gaps = [math.dist(a["position"],b["position"]) for a,b in pairs]
    velocity = [abs(a["speed_m_s"]-b["speed_m_s"]) for a,b in pairs]
    angles = [abs(math.remainder(x-y,360)) for a,b in pairs
              for x,y in zip(a["orientation_deg"],b["orientation_deg"])]
    fields = ("position","orientation_deg","control","exact_driving","elapsed_s","speed_m_s")
    return dict(paired_valid_frames=len(pairs),first_frames=len(first),second_frames=len(second),
                max_xyz_m=max(gaps,default=None),rms_xyz_m=math.sqrt(sum(g*g for g in gaps)/len(gaps)) if gaps else None,
                max_angle_deg=max(angles,default=None),max_speed_m_s=max(velocity,default=None),
                max_elapsed_delta_s=max((abs(a["elapsed_s"]-b["elapsed_s"]) for a,b in pairs),default=None),
                mismatched_relative_frames=sum(a["frame"]-first[0]["frame"]!=b["frame"]-second[0]["frame"]
                                               for a,b in zip(first,second)),
                mismatched_controls=sum(a["control"]!=b["control"] for a,b in pairs),
                mismatched_lanes=sum(lane_id(a["exact_driving"])!=lane_id(b["exact_driving"]) for a,b in pairs),
                identical=bool(pairs) and len(pairs)==len(first)==len(second)
                and all(a[k]==b[k] for a,b in pairs for k in fields))


REPEAT_TOLERANCES = {"max_xyz_m":.001,"max_angle_deg":.01,"max_speed_m_s":.01,
                     "max_elapsed_delta_s":.0001,"distance_delta_m":.01}


def repeat_assessment(original, repeat):
    comparison = repeat["repeat_comparison"]
    first,second = original["summary"],repeat["summary"]
    events = lambda summary: [(event["kind"],event.get("time_s")) for event in summary["events"]]
    earlier,later = events(first),events(second)
    same_events = len(earlier)==len(later) and all(
        kind==other and (time==then or (time is not None and then is not None
                                       and abs(time-then)<=REPEAT_TOLERANCES["max_elapsed_delta_s"]))
        for (kind,time),(other,then) in zip(earlier,later))
    distance_delta = abs(first["distance_before_fall_m"]-second["distance_before_fall_m"])
    values = {**comparison,"distance_delta_m":distance_delta}
    numeric = all(values[k] is not None and values[k]<=limit for k,limit in REPEAT_TOLERANCES.items())
    matched = (numeric and same_events and first["category"]==second["category"]
               and first["target_observed"]==second["target_observed"]
               and all(comparison[k] for k in ("same_start","same_vehicle","same_seed","same_transitions"))
               and comparison["original_finish"]==comparison["repeat_finish"]
               and comparison["paired_valid_frames"]==comparison["first_frames"]==comparison["second_frames"]
               and not any(comparison[k] for k in ("mismatched_relative_frames","mismatched_controls","mismatched_lanes")))
    return dict(original=original["id"],repeat=repeat["id"],tolerances=REPEAT_TOLERANCES,
                distance_delta_m=distance_delta,same_events=same_events,within_tolerance=matched,
                passed_success=matched and first["category"]=="success" and first["complete_recording"]
                and second["complete_recording"])


def campaign_decision(attempts, plan, discovery_completed):
    originals = [a for a in attempts if not a["repeat_of"]]
    successful = [a for a in originals if a["summary"]["category"]=="success"
                  and a["summary"]["complete_recording"]]
    repeats = [repeat_assessment(next(a for a in originals if a["id"]==repeat["repeat_of"]),repeat)
               for repeat in attempts if repeat["repeat_of"]]
    reproduced = {r["original"] for r in repeats if r["passed_success"]}
    hanging_lanes = {k for a in attempts if a["report"].get("termination")=="frame_watchdog"
                     for k,_ in a["summary"]["lanes"]}

    def clear_pair(a,b):
        if not {a["id"],b["id"]}&reproduced:
            return False
        if any(set(trial["case"]["witness"])&hanging_lanes or trial["case"]["nominal_m"]<500 for trial in (a,b)):
            return False
        reports = [trial["report"] for trial in (a,b)]
        if any("bounds_extent_m" not in r.get("vehicle_geometry",{}) or "start_transform" not in r for r in reports):
            return False
        radii = [math.hypot(*r["vehicle_geometry"]["bounds_extent_m"][:2])
                 +math.hypot(*r["vehicle_geometry"].get("bounds_center_m",[0.,0.])[:2]) for r in reports]
        distance = math.dist(*(r["start_transform"]["position"][:2] for r in reports))
        return distance>=60. and distance>sum(radii)

    pairs = [[a["id"],b["id"]] for a,b in combinations(successful,2) if clear_pair(a,b)]
    reached = discovery_completed and len(originals)==len(plan["discovery"])
    expected_repeats = [a["id"] for a in repeat_choices(originals,plan)] if reached else []
    finished = reached and expected_repeats==[a["repeat_of"] for a in attempts if a["repeat_of"]]
    return dict(static="statically_suitable",single_vehicle="mobility_validated" if successful else
                "experimentally_limited" if any(a["summary"]["category"]=="limited" for a in originals)
                else "criteria_not_met" if originals and any(a["summary"]["category"]=="mobility_error" for a in originals)
                else "technical_error" if originals else "not_investigated",
                reproducible_single_vehicle="mobility_validated" if reproduced else
                "criteria_not_met" if any(r["original"] in {a["id"] for a in successful} for r in repeats)
                else "not_investigated",two_vehicle_preparation="eligible" if finished and pairs else "criteria_not_met",
                two_vehicle="not_investigated",dynamic_v2x="not_investigated",completed=finished,
                successful_independent=[a["id"] for a in successful],successful_reproduced=sorted(reproduced),
                eligible_start_pairs=pairs,expected_repeats=expected_repeats,repeat_assessments=repeats)


def network_change(inventory,checkpoint):
    lanes = inventory["lanes"]
    edges = checkpoint["edges"]
    assessment = assess_network(lanes,edges,inventory["assessment"]["minimum_capacity_m"])
    result = {}
    for mode in ("baseline","exploration","conservative"):
        permitted = allowed_edges(edges,mode)
        graph = graph_statistics(lanes,permitted)
        forward,reverse = adjacency(lanes,permitted)
        candidates = assessment["candidates"]
        if mode=="baseline":
            candidates = inventory["assessment"]["candidates"]
        if mode=="conservative":
            candidates = assess_network(lanes,permitted,inventory["assessment"]["minimum_capacity_m"])["candidates"]
        starts = {key:c["reachable_sections"] for key,c in candidates.items() if c["eligible"]
                  and inventory["assessment"]["candidates"].get(key,{}).get("position_m") is not None}
        result[mode] = dict(allowed_edges=len(permitted),weak_sizes=graph["weak_component_sizes"],
                            strong_sizes=[len(c) for c in assessment["policies"][mode]["strong_components"]],
                            branches=assessment["policies"][mode]["branch_sections"],
                            cycle_reach=len(graph["lanes_reaching_cycle"]),
                            dead_ends=graph["directed_dead_ends"],
                            isolated=[key for key in sorted(lanes) if not forward[key] and not reverse[key]],
                            suitable_start_reach=starts)
    return result


def coverage(attempts,inventory):
    edges = inventory["edges"]
    lanes = inventory["lanes"]
    directed = {t["id"] for trial in attempts for t in trial["summary"]["observed_transitions"]}
    visited = {key for trial in attempts for key,_ in trial["summary"]["lanes"] if key in lanes}
    roads = {split_lane(k)[0] for k in visited}
    flagged = {k for k,e in edges.items() if e["geometric_features"]}
    return dict(observed_edges=sorted(directed),observed_lanes=sorted(visited),observed_roads=sorted(roads),
                denominators=dict(edges=len(edges),lanes=len(lanes),driving_roads=len({split_lane(k)[0] for k in lanes}),
                                  flagged_edges=len(flagged),unflagged_edges=len(edges)-len(flagged)),
                flagged_edges_observed=len(directed&flagged),unflagged_edges_observed=len(directed-flagged),
                starts_by_weak_component=dict(Counter(a["case"]["weak_component"] for a in attempts
                                                     if a["summary"]["frame_count"])))
