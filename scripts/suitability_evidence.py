"""Read-only adapters for the current map, mobility and channel evidence formats."""

from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

from experimental_iterative_validation import complete_recording, trajectory_signature
from experimental_map_validation import profile_key
from map_manifest import file_identity, read_xml, scene_identity

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"sionna"))
from mobility_replay import inspect_frames, sample_indices


def document(path):
    return json.loads(path.read_text())


def verified(root, ref):
    path=(root/ref["path"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Evidence path escapes project: {ref['path']}")
    if file_identity(path)["sha256"]!=ref["sha256"]:
        raise ValueError(f"Hash mismatch: {ref['path']}")
    return path


def verify_files(root, refs):
    return {name:verified(root,ref) for name,ref in refs.items()}


def same(value, expected, message):
    if value!=expected:
        raise ValueError(message)


def good_checks(checks):
    return bool(checks) and all(v is True for v in checks.values())


def record_id(refs):
    return refs["frames"]["sha256"]


def normalized_mobility(name, profile_sha, navigation, controls, cars, seconds, step, frames, tm_seed):
    return dict(configuration_id=name,profile_sha256=profile_sha,navigation_mode=navigation,
                navigation_sha256=profile_key(controls),vehicles=cars,seconds=seconds,rate_hz=1/step,
                tm_seed=tm_seed,recording_sha256=frames)


def relative_trajectory(frames):
    """Align independently recorded actor IDs and frame numbers by relative sample."""
    return profile_key([(row["elapsed_s"],[(v["vehicle_id"],v["position"],v["orientation_deg"],v["control"],
                          v["speed_m_s"],v["exact_driving"]) for v in row["vehicles"]])
                        for row in frames])


def load_frames(path):
    with path.open() as stream:
        return list(map(json.loads,stream))


def fleet_record(ref, files, identity, name):
    d=document(files["report"])
    r,e=d["report"],d["evaluation"]
    same(r["xodr_sha256"],identity["xodr"],"Mobility XODR differs")
    same(r["scenario"]["id"],name,"Unexpected fleet scenario")
    profile=r["profile"]
    same(profile_key(profile),r["profile_sha256"],"Fleet profile hash differs")
    same(profile["xodr_sha256"],identity["xodr"],"Fleet profile came from a different map")
    cars=r["vehicles"]
    frames=load_frames(files["frames"])
    step=profile["step_s"]
    same(step,.05,"Unsupported historic fleet step")
    # Historical single-car qualification duration in the profile was a discovery
    # duration. The fleet evaluation and common fixed-step record define this horizon.
    same(e["common_frames"],len(frames),"Unexpected historical fleet frame count")
    data=inspect_frames(frames,{k:v["actor_id"] for k,v in cars.items()},count=len(frames))
    full=len(frames)==1200 and not any(issues for _,issues in data)
    initial,_=data[0]
    starts=[initial[k]["position"] for k in sorted(initial)]
    initial_spacing=min(math.dist(a,b) for i,a in enumerate(starts) for b in starts[i+1:]) if full else None
    outcome=("mobility_validated" if full and r["status"]=="completed" and e["mobility_pass"] is True
             else "experimentally_limited" if full and r["status"]=="completed" and e.get("v2x_pass") is True
             else "criteria_not_met")
    if not full and (e["mobility_pass"] or e.get("v2x_pass")):
        raise ValueError(f"Incomplete or invalid fleet data: {name}")
    m=normalized_mobility(name,r["profile_sha256"],"validated_random_windows",
        dict(checkpoint=r["checkpoint_sha256"],excluded=r["excluded"],window_policy="RandomWindows",
             desired_speed_kmh=30.,vehicle_physics=profile["vehicle"]),
        [dict(id=k,model=profile["vehicle"]["blueprint"],seed=c["seed"],start=c["spawn"])
         for k,c in sorted(cars.items())],60.,step,record_id(ref),r["tm_seed"])
    return dict(mobility=m,outcome=outcome,navigation_pass=e["navigation_pass"],full_pose_record=full,
                initial_minimum_distance_m=initial_spacing,excluded=r["excluded"],profile=profile,
                statistics=e["vehicles"],vehicle_count=len(cars),artifacts=ref,radio=None,
                reproducibility="not_verified_here"), frames


def single_record(ref, files, identity, name):
    report=document(files["report"])
    frames=load_frames(files["frames"])
    if "iterations" in report:
        diagnosis=document(files["diagnosis"])
        profile=report["profile"]
        trial,=report["iterations"]
        same(profile["xodr_sha256"],identity["xodr"],"Single-vehicle XODR differs")
        same(diagnosis["xodr_sha256"],identity["xodr"],"Single-vehicle diagnosis came from another map")
        same(profile_key(profile),report["profile_sha256"],"Single-vehicle profile differs")
        same(diagnosis["profile_sha256"],report["profile_sha256"],"Single-vehicle diagnosis profile differs")
        same(trial["pose_signature"],trajectory_signature(frames),"Single-vehicle trajectory differs")
        same(trial["seed"],diagnosis["seed"],"Single-vehicle seed mismatch")
        slot=dict(id="v1",model=diagnosis["actor_type"],seed=diagnosis["seed"],start=diagnosis["spawn_lane"])
        validated=trial["acceptance"]["success"] is True and diagnosis["status"]=="completed"
        status="mobility_validated" if validated else "criteria_not_met"
        network=trial["network_before"]
        m=normalized_mobility(name,report["profile_sha256"],"validated_random_windows",
            dict(excluded=network["excluded"],desired_speed_kmh=report["iteration_limits"]["target_speed_kmh"]),
            [slot],report["iteration_limits"]["simulation_seconds"],profile["step_s"],record_id(ref),slot["seed"])
        stats=dict(distance_m=sum(math.dist(a["position"][:2],b["position"][:2]) for a,b in zip(frames,frames[1:])))
        navigation=validated
    else:
        cfg=document(files["configuration"])
        profile=cfg["profile"]
        same(profile["identity"],{k+"_sha256":v for k,v in identity.items()},
             "Single-vehicle corridor belongs to a different map")
        same(profile_key(profile),cfg["profile_sha256"],"Single-vehicle corridor profile differs")
        same(report["frames"]["sha256"],record_id(ref),"Single-vehicle frames differ")
        same(report["case"],cfg["case"],"Single-vehicle corridor case differs")
        same(report["id"],name,"Unexpected single-vehicle case")
        slot=dict(id="v1",model=profile["vehicle"],seed=cfg["case"]["seed"],start=cfg["case"]["spawn"])
        m=normalized_mobility(name,cfg["profile_sha256"],"restricted_corridor_windows",
            dict(plan_sha256=cfg.get("plan_sha256",profile["plan_sha256"]),case=cfg["case"],
                 allowed_edges=cfg.get("allowed_edge_ids",cfg.get("edge_ids"))),
            [slot],profile["seconds"],profile["step_s"],record_id(ref),slot["seed"])
        s=report["summary"]
        status={"success":"mobility_validated","limited":"experimentally_limited",
                "technical_error":"technical_error","mobility_error":"criteria_not_met"}[s["category"]]
        stats=dict(distance_m=s["distance_before_fall_m"],limitations=s["limitations"])
        navigation=s["target_observed"] and s["category"]=="success"
    full=complete_recording(frames,m["seconds"],1/m["rate_hz"]) and all(
        r["orientation_deg"] is not None and all(map(math.isfinite,r["orientation_deg"])) for r in frames)
    if status in {"mobility_validated","experimentally_limited"} and not full:
        raise ValueError("A positive single-vehicle evaluation requires complete poses")
    return dict(mobility=m,outcome=status,navigation_pass=navigation,profile=profile,
                full_pose_record=full,statistics=stats,vehicle_count=1,artifacts=ref,radio=None,
                technical_cause=report.get("report",{}).get("termination"),
                reproducibility="not_verified_here"),frames


def inspect_channels(files, frames, identity, rf, coord, scenario):
    """Bind the saved channel table, roles, phase gates and exact radio parameters."""
    run=document(files["channel_run"])
    config=document(files["channel_config"])
    same(run["identities"],identity,"Channel run belongs to a different map")
    same(run["stage"],"completed","Incomplete channel execution")
    refs=run.get("artifacts",run.get("file_hashes"))
    pins=config["artifacts"]
    for key in ("osm","xodr","scene","frames","report","transform","wp4_validation","antenna_measurement"):
        recorded=refs[key]["sha256"] if isinstance(refs[key],dict) else refs[key]
        same(recorded,pins[key]["sha256"],f"Channel metadata differs from input configuration: {key}")
        actual=(rf[key] if key in rf else coord[key])["sha256"]
        same(recorded,actual,f"Referenced channel input differs: {key}")
    same(run["rate_hz"],config["rate_hz"],"Channel cadence differs")
    same(run.get("solver",run.get("solver_final")),config["solver"],"Channel solver configuration differs")
    if not run["repeat_pass"]:
        raise ValueError("Missing channel reproducibility evidence")
    actors={v["id"] for v in scenario["mobility"]["vehicles"]}
    if "recording" in config:
        same(config["recording"],dict(scenario_id=scenario["mobility"]["configuration_id"],
             seeds={v["id"]:v["seed"] for v in scenario["mobility"]["vehicles"]}),
             "Channel run has a different recording configuration")
    antenna=run["antenna"]
    same(antenna,document(files["transform"])["em_polarization"] if "transform" in files
         else coord["antenna"],"Radio antenna interpretation differs from WP4")
    station=None
    if "station" in files:
        binding=config["scenario"]
        same(binding["frequency_hz"],run["frequency_hz"],"Radio frequency differs")
        same(config["scenario"]["antenna"],antenna,"Radio pattern differs")
        rsu=document(files["station"])
        pinned=file_identity(files["station"])["sha256"]
        same(pinned,pins["wp6_rsu"]["sha256"],"Station file differs")
        same(rsu["identities"],identity,"RSU belongs to another map")
        same(rsu["status"],"ok","Unverified RSU geometry")
        station_id,=run["stations"]
        same(run["stations"][station_id]["antenna"],rsu["antenna"],"Station coordinates differ")
        station=dict(id=station_id,artifact_sha256=pinned,height_m=rsu["height_m"],strategy=rsu["strategy"])
        links=[[item["tx"],item["rx"]] if isinstance(item,dict) else list(item) for item in binding["links"]]
    else:
        # Legacy WP5 has a single ordered pair declared through its recording.
        links=[["v1","v2"]]
    ids={(a,b) for a,b in links}
    if not ids or any(set(link)-actors-({station["id"]} if station else set()) for link in ids):
        raise ValueError("Incompatible requested link endpoints")
    by_frame={r["frame"]:r for r in frames}
    geometry={}
    with files["geometry"].open() as stream:
        for row in csv.DictReader(stream):
            number=int(row["frame"])
            vehicle=row["vehicle_id"]
            state=row["status"]
            key=number,vehicle
            if (number not in by_frame or vehicle not in actors or key in geometry
                    or int(row["world_id"])!=by_frame[number]["world_id"]
                    or state not in {"ok","missing_road_mesh"}
                    or (state=="ok" and row["road_hit"]!="True")):
                raise ValueError("Invalid, duplicated or unbound trajectory geometry")
            geometry[key]=state
    counts_geometry=Counter(geometry.values())
    same(dict(counts_geometry),run["geometry_counts"],"Geometry table differs from recorded gate")
    if len(geometry)!=len(frames)*len(actors):
        raise ValueError("Missing trajectory geometry rows")
    permitted=config["geometry"]["max_unvalidated_fraction"]
    for vehicle in actors:
        if sum(geometry[(frame,vehicle)]!="ok" for frame in by_frame)/len(frames)>permitted:
            raise ValueError("Unvalidated mesh coverage exceeds the recorded per-vehicle gate")
    expected={frames[i]["frame"]:frames[i] for i in sample_indices(len(frames),run["rate_hz"])}
    seen=set()
    counts=Counter()
    with files["channels"].open() as stream:
        for row in csv.DictReader(stream):
            frame=int(row["frame"])
            link=row["tx_id"],row["rx_id"]
            sample=frame,link
            if (frame not in expected or link not in ids or sample in seen
                    or int(row["world_id"])!=expected[frame]["world_id"]
                    or not math.isclose(float(row["elapsed_s"]),expected[frame]["elapsed_s"],abs_tol=.0001)
                    or row["link_id"]!="->".join(link)):
                raise ValueError("Incompatible, duplicate or unaligned channel row")
            state=row["status"]
            if state not in {"ok","no_paths","geometry_unvalidated","missing_road_mesh"}:
                raise ValueError(f"Channel row cannot qualify a replay: {state}")
            if state in {"ok","no_paths"} and any(geometry[(frame,k)]!="ok" for k in link if k in actors):
                raise ValueError("Computed channel for geometrically unvalidated pose")
            if state=="ok" and not all(math.isfinite(float(row[k])) for k in ("pathloss_db","fspl_db","rms_delay_spread_ns")):
                raise ValueError("Invalid channel metrics")
            if state=="no_paths" and row["pathloss_db"]:
                raise ValueError("No-path row carries a numeric pathloss")
            seen.add(sample)
            counts[state]+=1
    if len(seen)!=len(expected)*len(ids) or not counts["ok"]:
        raise ValueError("Incomplete channel samples")
    scenario["channel_counts"]=dict(counts)
    scenario["geometry_counts"]=dict(counts_geometry)
    scenario["geometry_accepted"]=True
    scenario["channel_software"]=run.get("software",{})
    scenario["radio"]=dict(kind="v2i" if station else "v2v",frequency_hz=run["frequency_hz"],rate_hz=run["rate_hz"],
                           links=links,fspl_model="free_space_3d",rsu=station,antenna=antenna,
                           vehicle_antennas_m={k:coord["local_antenna"] for k in actors},
                           solver=config["solver"])
