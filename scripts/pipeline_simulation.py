"""Fresh synchronized CARLA acquisition and provenance gates for the shared pipeline."""

from copy import deepcopy
import json
import math
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

from experimental_map_validation import lane_id, profile_key, require_compatible
from experimental_two_vehicle import MIN_DISTANCE, SECONDS, SPEED_KMH, STEP, evaluate_trial
from map_manifest import file_identity, write_manifest
from mobility_replay import inspect_frames
from pipeline_contract import PhaseFailure
from run_transfer_mobility import wait_until_server_free
from suitability_evidence import document, same, verified
from supervise_map_validation import memory_sample, supervise
from validate_pipeline import carla_slot, resource_summary


MOBILITY_TOLERANCES = {
    "seconds": .0001,
    "position_m": .001,
    "orientation_deg": .01,
    "speed_m_s": .01,
    "control": .00001,
    "distance_m": .01,
}
RAW_FILES = {"frames", "diagnosis", "collisions", "supervisor"}


def validate_live_options(config):
    options=config["simulation"]
    motion=config["mobility"]
    if (options["recovery"] is not False or motion["seconds"]!=SECONDS or motion["rate_hz"]!=1/STEP
            or options["step_s"]!=STEP or options["minimum_distance_m"]!=MIN_DISTANCE
            or options["desired_speed_kmh"]!=SPEED_KMH
            or options["mobility_tolerances"]!=MOBILITY_TOLERANCES
            or config["replay"]["qualification"]!="historical_reference"
            or config["replay"].get("fresh_recording")):
        raise PhaseFailure("invalid_configuration", "Expected the frozen single-attempt mobility and radio protocol")
    outputs=config["outputs"]
    video=outputs["video"]
    if video["enabled"] and (video.get("integration_version")!=1 or video.get("mode")!="carla_rgb"
            or video["fps"]!=20 or not outputs["visualization"]["enabled"] or config["radio"]["kind"]!="v2i"):
        raise PhaseFailure("invalid_configuration","Integrated video requires synchronized 20 Hz V2I display states")
    if video["enabled"] and (not 0<video.get("fov",0)<180 or
            not 1<=video.get("capture_max_rss_gib",config["resources"]["max_owned_rss_gib"])<=16):
        raise PhaseFailure("invalid_configuration","Invalid camera FOV or RGB process RSS cap")
    if outputs["radio_map"]["enabled"] and (not outputs["radio_map"].get("require_wp10_reference")
            or config["radio"]["kind"]!="v2i"):
        raise PhaseFailure("invalid_configuration","Use the pinned station and WP10 reference for a fresh urban raster")


def live_bindings(root, config, spec):
    """Prove that the pinned physical plan reproduces the admitted scenario before CARLA starts."""
    validate_live_options(config)
    opts=config["simulation"]
    files={key:file_identity(verified(root,opts[key])) for key in ("plan","checkpoint")}
    plan=document(Path(files["plan"]["path"]))
    prior=document(Path(files["checkpoint"]["path"]))
    reference=document(Path(spec["inputs"]["report"]["path"]))
    report=reference["report"]
    motion=config["mobility"]
    scenario=next((x for x in plan["scenarios"] if x["id"]==motion["configuration_id"]),None)
    if scenario is None:
        raise PhaseFailure("insufficient_mobility", "No approved physical plan for the requested case")
    require_compatible(prior,report["profile"])
    same(scenario,report["scenario"],"Frozen plan differs from the admitted scenario")
    same(plan["selection_seed"],motion["tm_seed"],"Traffic Manager seed mismatch")
    same(plan["xodr_sha256"],spec["identity"]["xodr"],"Plan belongs to another XODR")
    same(plan["excluded"],report["excluded"],"Plan exclusions differ from the admitted case")
    same(plan["checkpoint_sha256"],files["checkpoint"]["sha256"],"Archive checkpoint changed after planning")
    same(report["checkpoint_sha256"],files["checkpoint"]["sha256"],"Archive checkpoint differs from mobility evidence")
    same(plan["profile_sha256"],motion["profile_sha256"],"Live mobility profile differs")
    same(scenario["seeds"],[slot["seed"] for slot in motion["vehicles"]],"Seeds or vehicle order differ")
    same(plan["criteria"]["seconds"],SECONDS,"Historical acquisition duration differs")
    same(plan["criteria"]["step_s"],STEP,"Historical fixed step differs")
    same(opts["require_directed_navigation"],reference["evaluation"]["navigation_pass"],
         "The configured directional gate differs from the historical scope")
    for slot in motion["vehicles"]:
        seed=str(slot["seed"])
        start=(scenario.get("spawn_by_seed") or plan["references"])[seed]
        same(start["start"],slot["start"],"Stored spawn differs from the admitted slot")
    return files


def acquire(root, out, config, spec, deadline, *, on_progress=None):
    """Launch exactly one owned CARLA world and close it before any GPU computation."""
    folder=out/"mobility"
    folder.mkdir()
    limits=config["resources"]
    paths={key:verified(root,ref) for key,ref in spec["live_inputs"].items()}
    xodr=verified(root,spec["inputs"]["xodr"])
    remaining=min(deadline-time.monotonic(),limits["startup_timeout_s"]+95)
    free, _ = memory_sample((-1,))
    if (remaining<=0 or free<limits["minimum_available_ram_gib"]*1024**2
            or shutil.disk_usage(folder).free<1024**3):
        raise PhaseFailure("resource_limit","Insufficient pre-launch time, RAM or storage")
    args=SimpleNamespace(xodr=xodr,results=folder,carla_dir=root/"carla",trials=1,seeds=[],
                         reuse=paths["checkpoint"],wall_seconds=remaining,frame_timeout=limits["frame_timeout_s"],
                         frozen_checkpoint=True,diagnose_frame_stall=False,skip_intent_probe=False,
                         pilot_plan=paths["plan"],pilot_case=config["mobility"]["configuration_id"],
                         strict_readback=True,run_limits=limits,on_progress=on_progress)
    with carla_slot():
        wait_until_server_free()
        supervise(args)
    # The log can include late output from CARLA's navigation builder. Register an immutable copy.
    for name in ("server","runner"):
        shutil.copyfile(folder/f"{name}.log",folder/f"{name}_snapshot.log")
    trial=next(folder.glob("wp26_validation_*/trial"),None)
    raw={"supervisor":folder/"supervisor.json"}
    if trial:
        raw.update({n:trial/f"{n}.jsonl" for n in ("frames","collisions") if (trial/f"{n}.jsonl").is_file()})
        if (trial/"diagnosis.json").is_file():
            raw["diagnosis"]=trial/"diagnosis.json"
    return {key:file_identity(p) for key,p in raw.items()}, resource_summary(folder/"resources.jsonl")


def acquisition_failure(supervisor, diagnosis):
    reason=supervisor["stop"]
    if reason in {"memory_limit","disk_limit","wall_budget_exhausted"}:
        return "resource_limit"
    if reason=="frame_progress_timeout":
        return "frame_stall"
    if "startup_wall_s" not in diagnosis:
        return "carla_startup_timeout" if reason=="trial_setup_timeout" or "did not become ready" in diagnosis.get("error","") else "carla_initialization_failed"
    if diagnosis.get("readback") not in {"byte_identical","byte_widening_reversed"}:
        return "carla_initialization_failed"
    if not any(v.get("actor_id") for v in diagnosis["vehicles"].values()) or "Spawn failed" in diagnosis.get("error",""):
        return "actor_creation_failed"
    return "mobility_execution_failed"


def replay_raw_refs(root, spec, raw):
    if set(raw)!=RAW_FILES:
        raise PhaseFailure("invalid_poses", "The fresh recording lacks mandatory raw files")
    paths={name:verified(root,ref) for name,ref in raw.items()}
    run=document(paths["supervisor"])
    diagnosis=document(paths["diagnosis"])
    if run["exit_code"] or run["stop"]!="runner_exited" or diagnosis["status"]!="completed":
        raise PhaseFailure(acquisition_failure(run,diagnosis), "The recorded CARLA acquisition did not complete")
    if diagnosis.get("readback") not in {"byte_identical","byte_widening_reversed"} or diagnosis.get("recovery") is not False:
        raise PhaseFailure("incompatible_hash", "The current OpenDRIVE readback or recovery state is unverified")
    reference=document(Path(spec["inputs"]["report"]["path"]))["report"]
    for key in ("scenario","tm_seed","xodr_sha256","checkpoint_sha256","profile_sha256","excluded","profile"):
        same(diagnosis[key],reference[key],f"Fresh {key} differs from the admitted mobility configuration")
    if profile_key(diagnosis["profile"])!=diagnosis["profile_sha256"]:
        raise PhaseFailure("incompatible_hash","Fresh physical profile checksum differs")
    return paths,diagnosis,reference


def read_trace(path, code):
    try:
        with path.open() as stream:
            return [json.loads(line) for line in stream]
    except (ValueError,TypeError) as error:
        raise PhaseFailure(code,f"Unparseable recording {path.name}") from error


def evaluate_recording(root, spec, raw, *, require_navigation):
    """Rebuild the result from new synchronized poses and raw events, independent of the pilot verdict."""
    paths,diag,reference=replay_raw_refs(root,spec,raw)
    cars=diag["vehicles"]
    expected={v["id"]:v for v in spec["config"]["mobility"]["vehicles"]}
    same(set(cars),set(expected),"Fresh vehicle inventory differs from the requested model slots")
    for key,car in cars.items():
        same(car["seed"],expected[key]["seed"],"Physical attempt used a different seed")
        same(car["spawn"],expected[key]["start"],"Physical attempt used a different start")
        same(car["spawn_lane"],reference["vehicles"][key]["spawn_lane"],"Physical attempt used a different lane")
        if type(car["actor_id"]) is not int or car["actor_id"]<=0:
            raise PhaseFailure("invalid_poses","Missing or invalid spawned actor ID")
    frames=read_trace(paths["frames"],"invalid_poses")
    try:
        observations=inspect_frames(frames,{k:v["actor_id"] for k,v in cars.items()})
    except (ValueError,TypeError,KeyError,IndexError) as error:
        raise PhaseFailure("invalid_poses",str(error)) from error
    if any(issues for _,issues in observations):
        raise PhaseFailure("invalid_poses","Missing or invalid synchronized actor kinematics")
    for found,_ in observations:
        for key,row in found.items():
            control=row.get("control")
            numbers=(*row["velocity"],row["speed_m_s"],*(control or {}).values())
            if (row.get("vehicle_model")!=expected[key]["model"] or len(row["velocity"])!=3
                    or not control or set(control)!={"throttle","steer","brake"}
                    or not all(type(v) in (float,int) and math.isfinite(v) for v in numbers)
                    or row["speed_m_s"]<0):
                raise PhaseFailure("invalid_poses","Invalid or missing recorded model, control or velocity")
            if row["status"]=="fall_detected":
                cars[key].setdefault("first_fall",dict(elapsed_s=row["elapsed_s"],position=row["position"],
                                                      reference_waypoint=row["reference_waypoint"]))
    collisions=read_trace(paths["collisions"],"invalid_poses")
    for event in collisions:
        if event["vehicle_id"] not in cars:
            raise PhaseFailure("invalid_poses","Unknown collision-event actor")
    for key,car in cars.items():
        recorded=sum(event["vehicle_id"]==key for event in collisions)
        if recorded!=car["collision_events"]:
            raise PhaseFailure("invalid_poses","Collision stream differs from the recorded diagnostic count")
    graph=document(verified(root,spec["inputs"]["navigation_graph"]))
    same(graph["source"]["sha256"],spec["identity"]["xodr"],"Directed graph belongs to another map")
    evaluation=evaluate_trial(diag,frames,graph["edges"],diag["excluded"])
    passed=evaluation["mobility_pass"] and evaluation["v2x_pass"] and (
           not require_navigation or evaluation["navigation_pass"])
    validation=dict(schema_version=1,passed=passed,required_navigation=require_navigation,
                    frames_sha256=raw["frames"]["sha256"],map_identity=spec["identity"],
                    physical_mobility_pass=evaluation["mobility_pass"],v2x_pose_pass=evaluation["v2x_pass"],
                    directed_navigation_pass=evaluation["navigation_pass"],
                    scope="fresh_synchronized_physics")
    report=dict(report=diag,evaluation=evaluation,recording_validation=validation)
    return report,frames


def bind_current(spec, raw, verdict):
    spec["adapter"]["artifacts"].update(frames=raw["frames"],report=verdict)
    spec["current_recording"]={"frames":raw["frames"],"report":verdict}
    spec["reference_profile"]=False


def generated_replay(config, raw, report):
    replay=deepcopy(config)
    replay["mode"]="replay"
    replay.pop("simulation")
    if replay["outputs"]["video"].get("integration_version")==1:
        replay["outputs"]["video"]["enabled"]=False
        replay["outputs"]["radio_map"]["enabled"]=False
    previous=replay["mobility"]["recording_sha256"]
    replay["mobility"]["recording_sha256"]=raw["frames"]["sha256"]
    replay["replay"]["fresh_recording"]=dict(schema_version=1,reference_recording_sha256=previous,
                     raw=raw,report=report,require_directed_navigation=config["simulation"]["require_directed_navigation"])
    return replay


def compare_to_history(root, spec, frames, verdict):
    history=document(verified(root,spec["inputs"]["report"]))
    previous=read_trace(verified(root,spec["inputs"]["frames"]),"invalid_poses")
    graph=document(verified(root,spec["inputs"]["navigation_graph"]))["edges"]
    reference=history["report"]
    # Older A1 summaries predate explicit stop intervals. Derive equivalent summaries
    # from both streams under the same checks rather than comparing report schemas.
    baseline=evaluate_trial(reference,previous,graph,reference["excluded"])
    return compare_mobility(frames,previous,verdict["evaluation"],baseline,
                            verdict["report"]["vehicles"],reference["vehicles"])


def compare_mobility(current, reference, evaluation, baseline, new_details=None, old_details=None):
    """Align trajectories, transitions and separation by relative sample and scenario ID."""
    def pairs(frame):
        if "pairs" in frame:
            return {tuple(sorted(p["vehicle_ids"])):p["distance_3d_m"] for p in frame["pairs"]}
        return {tuple(sorted(v["vehicle_id"] for v in frame["vehicles"])):frame["distance_3d_m"]}

    differences={}
    for key,here in evaluation["vehicles"].items():
        old=baseline["vehicles"][key]
        fields=(("position_m","position"),("orientation_deg","orientation_deg"),("speed_m_s","speed_m_s"),
                ("control","control"))
        maxima={name:0. for name,_ in fields}
        disagreements=dict(lane=0,validity=0,status=0)
        for new_frame,old_frame in zip(current,reference):
            a,b=(next(v for v in f["vehicles"] if v["vehicle_id"]==key) for f in (new_frame,old_frame))
            residual={
                "position_m":math.dist(a["position"],b["position"]),
                "orientation_deg":max(abs(math.remainder(x-y,360.))
                                      for x,y in zip(a["orientation_deg"],b["orientation_deg"])),
                "speed_m_s":abs(a["speed_m_s"]-b["speed_m_s"]),
                "control":max(abs(a["control"][k]-b["control"][k]) for k in a["control"]),
            }
            for name,value in residual.items():
                maxima[name]=max(maxima[name],value)
            disagreements["validity"]+=a["valid"]!=b["valid"]
            disagreements["status"]+=a["status"]!=b["status"]
            disagreements["lane"]+=lane_id(a["exact_driving"])!=lane_id(b["exact_driving"])
        maxima["distance_m"]=abs(here["distance_before_fall_m"]-old["distance_before_fall_m"])
        events=("observed_transitions","lanes","collisions","fall","stop_intervals","intent_warnings",
                "finish_reason","excluded_entries")
        matches={k:profile_key(here.get(k))==profile_key(old.get(k)) for k in events}
        if new_details is not None and old_details is not None:
            matches["navigation_windows"]=new_details[key].get("path_windows")==old_details[key].get("path_windows")
        differences[key]=dict(maxima=maxima,mismatched_samples=disagreements,matched_events=matches,
                              within_tolerance=all(value<=MOBILITY_TOLERANCES[k] for k,value in maxima.items())
                              and not any(disagreements.values()) and all(matches.values()))
    pair_distance=0.
    time_delta=0.
    for new,old in zip(current,reference):
        a,b=pairs(new),pairs(old)
        same(set(a),set(b),"Pair identities differ in trajectory comparison")
        pair_distance=max(pair_distance,max(abs(a[k]-b[k]) for k in a))
        time_delta=max(time_delta,abs(new["elapsed_s"]-old["elapsed_s"]))
    return dict(tolerances=MOBILITY_TOLERANCES,frames=len(current),reference_frames=len(reference),
                max_time_s=time_delta,max_pair_distance_m=pair_distance,vehicles=differences,
                within_tolerance=len(current)==len(reference) and time_delta<=MOBILITY_TOLERANCES["seconds"]
                and pair_distance<=MOBILITY_TOLERANCES["distance_m"] and all(v["within_tolerance"] for v in differences.values()))
