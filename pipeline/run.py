"""Common entry point for map validation, fresh simulation and offline replay."""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"scripts"),str(ROOT/"sionna")]

from assess_map_suitability import assess, build_inventory
from channel_metrics import free_space_pathloss_db
from experimental_map_validation import profile_key
from map_manifest import file_identity, write_manifest
from mobility_replay import sample_indices
from pipeline_contract import (MODES,PhaseFailure,new_manifest,record_phase,utc_now,validate_config)
from replay_inputs import load_inputs
from replay_statistics import (TOLERANCES, checked_index, compare_channels, compare_relative_channels,
                               distribution, read_csv, summary)
from suitability_evidence import document, verified
from supervise_map_validation import memory_sample, stop_owned


SOLVER_INTEGERS = {"seed", "max_depth", "max_num_paths_per_src", "samples_per_src"}
SOLVER_SWITCHES = {"synthetic_array", "los", "specular_reflection", "diffuse_reflection",
                   "refraction", "diffraction", "edge_diffraction"}
OPTIONAL_PHASES = {"visualization", "video", "radio_map"}


def resolved_refs(refs):
    return {k:dict(path=str(verified(ROOT,ref)),sha256=ref["sha256"]) for k,ref in refs.items()}


def allocate(base):
    base.mkdir(parents=True,exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="replay_",dir=base)).resolve()


def reject_initial(out, config_path, code, error, config=None):
    now=utc_now()
    mode=config.get("mode") if isinstance(config,dict) else None
    mode=mode if isinstance(mode,str) else None
    phases={x:{"status":"blocked","blocked_by":"configuration"} for x in MODES.get(mode,MODES["replay"])}
    phases["configuration"]=dict(status="failed",finished_at=now,error=dict(
        code=code,kind="criteria_not_met" if code!="missing_artifact" else "missing_evidence",detail=str(error)))
    snapshot=out/"configuration_input.json"
    write_manifest(out/"run_manifest.json",dict(schema_version=1,run_id=str(uuid4()),status="rejected",
                   outcome="rejected",mode=mode,
                   configuration=config,configuration_source=str(config_path),
                   started_at=now,finished_at=now,inputs={"scenario":file_identity(snapshot,out)}
                   if snapshot.is_file() else {},outputs={},phases=phases))


def preflight(config,out):
    opts=config["replay"]
    if opts["qualification"] not in {"historical_reference","new_radio_experiment"}:
        raise PhaseFailure("invalid_configuration","Unexpected replay qualification policy")
    radio=config["radio"]
    solver=radio["solver"]
    if (set(solver)!=SOLVER_INTEGERS|SOLVER_SWITCHES
            or any(type(solver[k]) is not bool for k in SOLVER_SWITCHES)
            or any(type(solver[k]) is not int or solver[k]<0 for k in SOLVER_INTEGERS)
            or not solver["samples_per_src"] or not solver["max_num_paths_per_src"]
            or not solver["synthetic_array"]):
        raise PhaseFailure("invalid_configuration","Unsupported SISO replay solver settings")
    if config["mobility"]["rate_hz"]!=20:
        raise PhaseFailure("invalid_configuration","The verified replay adapter expects 20 Hz mobility")
    catalog_path=verified(ROOT,opts["catalog"])
    catalog=document(catalog_path)
    source=verified(ROOT,{"path":config["map"]["osm_input"],"sha256":config["map"]["identity"]["osm"]})
    evidence=build_inventory(ROOT,catalog)
    live=config["mode"]=="simulate"
    fresh=opts.get("fresh_recording")
    historical=config
    if live or fresh is not None:
        historical=dict(config,mode="replay",mobility=dict(config["mobility"]))
        if fresh is not None:
            historical["mobility"]["recording_sha256"]=fresh["reference_recording_sha256"]
    decision=assess(historical,evidence)
    admission=assess(config,evidence) if live else decision
    qualification=dict(decision=admission,issues=evidence["issues"],
                       static=evidence["static"],coordinates=evidence["coordinates"])
    if live or fresh is not None:
        qualification.update(historical_reference=decision,active_recording_qualified=False)
    write_manifest(out/"validation/eligibility.json",qualification)
    if not decision["admission"]["recorded_channel_experiment"]:
        reasons=[*decision["incompatible"],*decision["missing"],*decision["not_met"]]
        issues=[i for i in evidence["issues"] if i["scope"] in
                {"static","coordinates",config["mobility"]["configuration_id"],
                 config["mobility"]["configuration_id"]+".radio"}]
        kinds={i["kind"] for i in issues}
        code=("upstream_technical_error" if decision["technical_errors"] else
              "incompatible_hash" if decision["incompatible"] else
              "missing_artifact" if "missing" in kinds else
              "incompatible_hash" if "incompatible" in kinds else
              "rsu_unsuitable" if "station_links_or_antenna_geometry" in reasons else
              "insufficient_mobility" if "recorded_configuration_for_vehicle_count" in reasons else
              "profile_not_admitted")
        raise PhaseFailure(code,f"Replay not admitted: {reasons}; evidence issues: {issues}")
    exact=decision["admission"]["qualified_v2x_result"]
    if live and not admission["admission"]["live_reference_candidate"]:
        raise PhaseFailure("insufficient_mobility","Use validate for this new mobility configuration")
    if opts["qualification"]=="historical_reference" and not exact:
        raise PhaseFailure("profile_not_admitted","Changed radio profile requires explicit new_radio_experiment")
    case=next(c for c in evidence["cases"] if c["mobility"]["configuration_id"]==decision["case"])
    static=catalog["files"]
    common={to:static[fr] for to,fr in (("osm","osm"),("xodr","xodr"),("scene","scene"),
                    ("transform","transform"),("wp4_validation","alignment"),
                    ("antenna_measurement","antenna_measurement"))}
    roles={k:case["artifacts"][k] for k in ("frames","report","channels","geometry","channel_run","channel_config")}
    paths=resolved_refs({**common,**roles})
    if live or fresh is not None:
        paths.update(resolved_refs({"navigation_graph":static["graph"]}))
    if "reference_states" in opts:
        paths.update(resolved_refs({"reference_states":opts["reference_states"]}))
    archive=document(Path(paths["channel_config"]["path"]))
    motion=config["mobility"]
    adapters={k:paths[k] for k in (*common,"frames","report")}
    adapter=dict(artifacts=adapters,recording=dict(scenario_id=motion["configuration_id"],
                 seeds={c["id"]:c["seed"] for c in motion["vehicles"]}),geometry=archive["geometry"])
    stations={}
    if config["radio"]["rsu"]:
        ref=case["artifacts"]["station"]
        paths.update(resolved_refs({"station":ref}))
        station=document(Path(paths["station"]["path"]))
        if opts.get("station_position_m")!=station["antenna"]:
            raise PhaseFailure("rsu_unsuitable","Configured antenna coordinates differ from the bound placement")
        stations[config["radio"]["rsu"]["id"]]=station
    elif opts.get("station_position_m") is not None:
        raise PhaseFailure("rsu_unsuitable","V2V has no stationary antenna")
    limits=opts["comparison_tolerances"]
    if set(limits)!=set(TOLERANCES) or any(type(v) not in (int,float) or not 0<v<=TOLERANCES[k] for k,v in limits.items()):
        raise PhaseFailure("invalid_configuration","Invalid or relaxed comparison tolerances")
    spec=dict(config=config,radio=config["radio"],vehicle_count=config["vehicle_count"],
              identity=evidence["identity"],identity_inputs={"osm":file_identity(source)},inputs=paths,
              adapter=adapter,stations=stations,reference_profile=exact,tolerances=limits)
    if live:
        from pipeline_simulation import live_bindings

        spec["live_inputs"]=live_bindings(ROOT,config,spec)
    if fresh is not None:
        from pipeline_simulation import bind_current, evaluate_recording

        if (fresh["schema_version"]!=1 or fresh["raw"]["frames"]["sha256"]!=motion["recording_sha256"]
                or fresh["require_directed_navigation"] is not document(Path(paths["report"]["path"]))["evaluation"]["navigation_pass"]):
            raise PhaseFailure("incompatible_hash","Fresh replay recording hash or navigation policy changed")
        verdict,_=evaluate_recording(ROOT,spec,fresh["raw"],
                                     require_navigation=fresh["require_directed_navigation"])
        ref=fresh["report"]
        if (not verdict["recording_validation"]["passed"]
                or profile_key(verdict)!=profile_key(document(verified(ROOT,ref)))):
            raise PhaseFailure("mobility_criteria_failed","Fresh evidence no longer satisfies the raw recording gate")
        bind_current(spec,fresh["raw"],ref)
        write_manifest(out/"validation/fresh_recording_gate.json",verdict["recording_validation"])
        qualification["active_recording_qualified"]=True
        qualification["fresh_recording_gate"]=verdict["recording_validation"]
        write_manifest(out/"validation/eligibility.json",qualification)
    write_manifest(out/"resolved.json",spec)
    write_manifest(out/"adapter.json",adapter)
    return spec


def gpu_snapshot():
    fields="index,memory.used,memory.free,driver_version"
    query=subprocess.run(["nvidia-smi",f"--query-gpu={fields}","--format=csv,noheader,nounits"],
                         capture_output=True,text=True,timeout=3,check=True)
    return [dict(index=int(i),used_mib=int(u),free_mib=int(f),driver=v)
            for i,u,f,v in (map(str.strip,line.split(",")) for line in query.stdout.splitlines())]


def software_preflight(out,python):
    if not python.is_file():
        raise PhaseFailure("software_unavailable","Existing Sionna virtual environment is missing")
    try:
        gpus=gpu_snapshot()
        free,_,_=memory_sample((-1,-2))
        command="import json; import drjit; import mitsuba as mi; import sionna.rt; from importlib.metadata import version; print(json.dumps({**{k: version(k) for k in ('sionna-rt','drjit','mitsuba','numpy','matplotlib')}, 'backend':mi.variant()}))"
        probe=subprocess.run([python,"-c",command],capture_output=True,text=True,timeout=30,check=True)
        software=json.loads(probe.stdout.splitlines()[-1])
    except (OSError,ValueError,IndexError,subprocess.SubprocessError) as error:
        raise PhaseFailure("software_unavailable",f"CUDA readiness: {error}") from error
    if not gpus or not software["backend"] or not software["backend"].startswith("cuda") or software["sionna-rt"]!="1.2.2":
        raise PhaseFailure("software_unavailable",f"Expected the installed verified 1.2.2 CUDA environment: {software}")
    return dict(software=software,gpus=gpus,available_ram_kib=free,disk_free_bytes=shutil.disk_usage(out).free)


def process_gpu_mib(pid):
    query=subprocess.run(["nvidia-smi","--query-compute-apps=pid,used_gpu_memory","--format=csv,noheader,nounits"],
                         capture_output=True,text=True,timeout=3,check=True)
    memory=[int(mem) for the_pid,mem in (map(str.strip,line.split(",")) for line in query.stdout.splitlines())
            if the_pid==str(pid) and mem.isdecimal()]
    return sum(memory) if memory else None


def worker(phase,out,python,deadline,config):
    limits=config["resources"]
    stdout=out/"logs"/f"{phase}.log"
    measurements=out/"logs"/f"{phase}_resources.jsonl"
    started=time.monotonic()
    env=dict(os.environ,MPLBACKEND="Agg",MPLCONFIGDIR=str(out/"logs/matplotlib"))
    Path(env["MPLCONFIGDIR"]).mkdir(exist_ok=True)
    samples=[]
    max_rss=(config["outputs"]["video"].get("capture_max_rss_gib",limits["max_owned_rss_gib"])
             if phase=="video_capture" else limits["max_owned_rss_gib"])
    script="pipeline_video.py" if phase.startswith("video_") else "pipeline_replay_worker.py"
    interpreter=sys.executable if phase=="video_capture" else python
    with stdout.open("x") as stream,measurements.open("x") as trace:
        p=subprocess.Popen([interpreter,str(ROOT/"sionna"/script),phase,str(out)],cwd=ROOT,
                           env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        code,detail=None,None
        try:
            while p.poll() is None:
                free,rss,_=memory_sample((p.pid,-1))
                disk=shutil.disk_usage(out).free
                gpus=gpu_snapshot()
                sample=dict(elapsed_s=time.monotonic()-started,host_available_kib=free,owned_rss_kib=rss,
                            gpu_process_mib=process_gpu_mib(p.pid),gpus=gpus,disk_free_bytes=disk)
                samples.append(sample)
                trace.write(json.dumps(sample)+"\n")
                trace.flush()
                if (free<limits["minimum_available_ram_gib"]*1024**2 or rss>max_rss*1024**2
                        or disk<1024**3 or time.monotonic()>=deadline):
                    code,detail="resource_limit",f"Stopped {phase} at host RAM, RSS, disk or wall-clock limit"
                    stop_owned(p)
                    break
                time.sleep(.5)
        except (KeyboardInterrupt,subprocess.SubprocessError,OSError):
            if p.poll() is None:
                stop_owned(p)
            raise
        finally:
            if phase=="video_capture":
                stop_owned(p)
    measurements=dict(wall_s=time.monotonic()-started,samples=len(samples),
            peak_owned_rss_kib=max((s["owned_rss_kib"] for s in samples),default=0),
            peak_gpu_process_mib=max((s["gpu_process_mib"] for s in samples if s["gpu_process_mib"] is not None),default=None),
            peak_gpu_total_mib=max((g["used_mib"] for s in samples for g in s["gpus"]),default=None),
            minimum_available_ram_kib=min((s["host_available_kib"] for s in samples),default=None),
            minimum_disk_free_bytes=min((s["disk_free_bytes"] for s in samples),default=None))
    return dict(code=code,detail=detail,exit_code=p.returncode,measurements=measurements)


def file_refs(out,*locations):
    result={}
    for path in locations:
        p=out/path
        files=sorted(p.iterdir()) if p.is_dir() else [p]
        for f in files:
            if f.is_file():
                relative=str(f.relative_to(out))
                result[relative]=file_identity(f,out)
    return result


def compare_geometry(current, reference, tolerance):
    def index(rows):
        result={(r["world_id"],r["frame"],r["vehicle_id"]):r for r in rows}
        if len(result)!=len(rows):
            raise ValueError("Duplicate geometry reference coordinates")
        return result
    a,b=map(index,(current,reference))
    flags=[]
    maximum=0.
    for key in sorted(a.keys()|b.keys()):
        if key not in a or key not in b:
            flags.append(dict(key=key,difference="inventory"))
            continue
        if a[key]["status"]!=b[key]["status"]:
            flags.append(dict(key=key,difference="status"))
        for pos in ("actor","antenna"):
            x,y=a[key][pos],b[key][pos]
            if bool(x)!=bool(y):
                flags.append(dict(key=key,difference=pos))
            elif x:
                error=math.dist(json.loads(x),json.loads(y))
                maximum=max(maximum,error)
                if error>tolerance:
                    flags.append(dict(key=key,difference=pos,error_m=error))
    return dict(passed=not flags,compared=len(a.keys()&b.keys()),differences=flags,max_difference_m=maximum)


def validate_statistics(out,spec,frames,resources):
    radio=spec["radio"]
    rows=read_csv(out/"channels/channel.csv")
    grid=[frames[i] for i in sample_indices(len(frames),radio["rate_hz"])]
    checked_index(rows,grid,radio["links"],frequency_hz=radio["frequency_hz"],fspl=free_space_pathloss_db)
    telemetry=read_csv(out/"channels/frame_timing.csv")
    if [int(row["frame"]) for row in telemetry]!=[frame["frame"] for frame in grid]:
        raise ValueError("Solver runtime records must match the common frame grid")
    solver_ms=[float(row["solver_wall_s"])*1000 for row in telemetry]
    by_link={f"{a}->{b}":summary([r for r in rows if r["link_id"]==f"{a}->{b}"],len(grid))
             for a,b in radio["links"]}
    per_vehicle={key:[name for name in by_link if key in name.split("->")]
                 for key in spec["adapter"]["recording"]["seeds"]}
    data=dict(frame_times=len(grid),global_statistics=summary(rows,len(grid)*len(by_link)),
              links=by_link,vehicles=per_vehicle,resources=resources,
              solver_calls=sum(int(row["solver_calls"]) for row in telemetry),
              solver_duration_per_common_frame_ms=distribution(solver_ms),
              run=document(out/"channels/run.json"))
    if spec["reference_profile"]:
        comparison=compare_channels(rows,read_csv(spec["inputs"]["channels"]["path"]),spec["tolerances"])
        geometry=compare_geometry(read_csv(out/"geometry/geometry.csv"),
                                  read_csv(spec["inputs"]["geometry"]["path"]),spec["tolerances"]["position_m"])
        write_manifest(out/"analysis/reference_comparison.json",dict(channels=comparison,geometry=geometry))
        data["reference_passed"]=comparison["passed"] and geometry["passed"]
    if "current_recording" in spec:
        recording=spec["current_recording"]["frames"]["sha256"]
        if data["run"]["frames_sha256"]!=recording:
            raise PhaseFailure("incompatible_hash","Solver output references another recording")
        proof=dict(passed=True,frames_sha256=recording,checked_links=len(rows),
                   checks=["frame_link_product","analytical_fspl","distance","channel_metrics_and_status"])
        if spec["config"]["mode"]=="simulate":
            reference=read_csv(spec["inputs"]["channels"]["path"])
            comparison=compare_relative_channels(rows,reference,spec["tolerances"])
            write_manifest(out/"analysis/reference_comparison.json",comparison)
            proof.update(passed=comparison["passed"],comparable_historical_rows=comparison["comparable"],
                         changed_antenna_positions=len(comparison["changed_antenna_positions"]))
            data["reference_passed"]=comparison["passed"]
        write_manifest(out/"analysis/channel_validation.json",proof)
    write_manifest(out/"analysis/statistics.json",data)
    if data.get("reference_passed") is False:
        raise PhaseFailure("reference_regression","Channel or geometry differs from the predeclared reference tolerances")
    return data


def prepare_video(out,spec,frames):
    opts=spec["config"]["outputs"]["video"]
    mode=opts.get("mode","offline_map")
    report=dict(mode=mode,stage="not_rendered",carla_started=False)
    if mode=="existing_rgb":
        refs=resolved_refs(spec["config"]["replay"].get("rgb_capture",{}))
        source=Path(refs["metadata"]["path"])
        meta=document(source)
        from render_replay_overlays import read_capture
        rows,sequence=read_capture(source.parent,[f["frame"] for f in frames])
        if (Path(refs["index"]["path"])!=source.parent/"rgb_index.jsonl"
                or meta["xodr_sha256"]!=spec["identity"]["xodr"] or not spec["reference_profile"]
                or [meta["camera_spec"][k] for k in ("width","height")]!=opts["resolution"]
                or opts["fps"]!=spec["config"]["mobility"]["rate_hz"]):
            raise ValueError("Incompatible published RGB capture")
        sources=resolved_refs(meta["input_sources"])
        wp8=document(Path(sources["wp8_run"]["path"]))
        if (wp8["wp7_artifacts"]["frames"]["sha256"]!=spec["inputs"]["frames"]["sha256"]
                or wp8["scenario_id"]!=spec["config"]["mobility"]["configuration_id"]):
            raise ValueError("RGB capture belongs to another mobility recording")
        report.update(stage="compatible_capture_prepared",frames=len(rows),sequence_sha256=sequence,
                      source_refs=refs,rgb_pixels_verified=False,encoding="not_executed")
    elif mode in {"offline_map","carla_rgb"}:
        report["reason"]=("Offline map frame renderer prepared, video encoding not integrated"
                          if mode=="offline_map" else "New CARLA RGB capture disabled in offline replay")
    else:
        raise ValueError("Unknown optional video mode")
    write_manifest(out/"video/preparation.json",report)
    return report


def verify_complete_output(out,manifest,frames):
    """Audit the published artifacts and summarize both the physics and optional products."""
    for phase in manifest["phases"].values():
        if phase["status"]=="passed":
            require={**phase.get("artifacts",{})}
            for step in phase.get("subphases",{}).values():
                if step["status"]=="passed":
                    require.update(step["artifacts"])
            for key,ref in require.items():
                if file_identity(out/ref["path"],out)!=ref:
                    raise PhaseFailure("incompatible_hash",f"Final artifact changed: {key}")
    pose=document(out/"validation/mobility_validation.json")
    channel=document(out/"analysis/statistics.json")
    geometry=document(out/"geometry/validation.json")
    products={}
    for name,file in (("video","video/validation.json"),("radio_map","radio_map/statistics.json")):
        state=manifest["phases"][name]["status"]
        products[name]={"status":state}
        if state=="passed":
            products[name]["summary"]=document(out/file)
    tasks={name:{k:phase[k] for k in ("status","started_at","finished_at","measurements","subphases") if k in phase}
           for name,phase in manifest["phases"].items()}
    return dict(passed=pose["recording_validation"]["passed"] and geometry["passed"] and
                       document(out/"analysis/channel_validation.json")["passed"] and
                       all(products[key]["status"]==("passed" if manifest["configuration"]["outputs"][key]["enabled"]
                               else "skipped") for key in products),
                run_id=manifest["run_id"],recording=manifest["recording"],duration_s=len(frames)*.05,
                frames=len(frames),poses=sum(len(f["vehicles"]) for f in frames),
                geometry=geometry,vehicles=pose["evaluation"]["vehicles"],
                physical_pair_distances_m=distribution([pair["distance_3d_m"] for f in frames for pair in f["pairs"]]),
                channels=channel,products=products,phases=tasks)


def output_step(out,manifest,name,phase,python,deadline,config,*paths):
    path=out/"run_manifest.json"
    if time.monotonic()>=deadline:
        raise PhaseFailure("resource_limit","Optional output wall-clock budget elapsed")
    steps=manifest["phases"][name].setdefault("subphases",{})
    state=steps[phase]=dict(status="running",started_at=utc_now())
    write_manifest(path,manifest)
    try:
        results=worker(phase,out,python,deadline,config)
        state["measurements"]=results["measurements"]
        state["artifacts"]=file_refs(out,*paths,f"logs/{phase}.log",f"logs/{phase}_resources.jsonl")
        if results["code"] or results["exit_code"]:
            raise PhaseFailure(results["code"] or "optional_output_failed",
                               results["detail"] or f"{phase} returned {results['exit_code']}")
        state["status"]="passed"
    except Exception as error:
        state.update(status="failed",error=str(error))
        raise
    finally:
        state["finished_at"]=utc_now()
        write_manifest(path,manifest)


def integrated_video(out,manifest,config,spec,python,deadline,*,resume=False):
    path=out/"run_manifest.json"
    if manifest["phases"]["visualization"]["status"]!="passed" or not spec.get("current_recording"):
        raise PhaseFailure("optional_output_unavailable","Fresh recording and accepted display states are required")
    options=config["outputs"]["video"]
    keys=dict(resolved="resolved.json",states="visualization/visualization.csv",geometry="geometry/geometry.csv",
              channels="channels/channel.csv",channel_validation="analysis/channel_validation.json",
              visualization_summary="visualization/summary.json",cases="visualization/comparison_frames.json")
    camera=dict(zip(("width","height"),options["resolution"],strict=True),fov=options["fov"])
    sources={key:file_identity(out/p) for key,p in keys.items()}
    sources["motion"]=spec["current_recording"]["frames"]
    inputs=dict(sources=sources,camera=camera,startup_timeout_s=config["resources"]["startup_timeout_s"])
    binding=out/"video/inputs.json"
    if resume:
        if document(binding)!=inputs:
            raise PhaseFailure("incompatible_hash","Video retry does not match the recorded input bundle")
    else:
        write_manifest(binding,inputs)
    record_phase(path,manifest,"video","running")
    for phase,files in (
        ("video_capture",("video/capture/capture.json","video/capture/rgb_index.jsonl")),
        ("video_overlays",("video/overlays/overlays.json","video/overlays/overlay_index.jsonl","video/samples.json")),
        ("video_map_frames",("video/map_frames.json",)),
        ("video_encoding",("video/encoding.json","video/mp4")),
        ("video_validation",("video/validation.json",)),
    ):
        saved=manifest["phases"]["video"].get("subphases",{}).get(phase,{})
        if resume and saved.get("status")=="passed":
            for ref in saved["artifacts"].values():
                if file_identity(out/ref["path"],out)!=ref:
                    raise PhaseFailure("incompatible_hash",f"Completed video stage changed: {phase}")
            continue
        output_step(out,manifest,"video",phase,python,deadline,config,*files)
    proof=document(out/"video/validation.json")
    record_phase(path,manifest,"video","passed",artifacts=file_refs(out,"video","video/mp4"),validation={
        "frames":proof["frames"],"states":proof["states"],"base_sequence_sha256":proof["base_sequence_sha256"]})


def run(config_path, base, *, preflight_only=False):
    out=allocate(base)
    print(out,flush=True)
    for folder in ("validation","geometry","channels","analysis","visualization","video","radio_map","logs"):
        (out/folder).mkdir()
    snapshot=out/"configuration_input.json"
    try:
        raw=config_path.read_bytes()
        snapshot.write_bytes(raw)
        config=json.loads(raw)
        validate_config(config)
        if config["mode"] in {"replay","simulate"} and (not config.get("radio") or "replay" not in config):
            raise PhaseFailure("invalid_configuration","Radio and hash-bound reference inputs are mandatory")
        if config["mode"]=="simulate":
            from pipeline_simulation import validate_live_options

            validate_live_options(config)
    except (OSError,ValueError,TypeError,KeyError,AttributeError,PhaseFailure) as error:
        code=getattr(error,"code","missing_artifact" if isinstance(error,FileNotFoundError) else "invalid_configuration")
        reject_initial(out,config_path,code,error,locals().get("config"))
        print(error,file=sys.stderr)
        return 2,out
    refs={"scenario":file_identity(snapshot,out)}
    manifest=new_manifest(config,{"python_entrypoint":sys.version.split()[0]},inputs=refs)
    manifest["configuration_source"]=str(config_path.resolve())
    live=config["mode"]=="simulate"
    manifest["execution_scope"]=("inputs_only" if preflight_only else "fresh_simulation" if live else "full_offline_replay")
    path=out/"run_manifest.json"
    manifest["limitations"]=[
        "Static Sionna environment with virtual moving antennas",
        "No propagation path found is a solver outcome, not a measured communication failure",
        "Fleet admission is scoped to the pinned reference and fresh recording" if live else
        "Offline replay uses an existing mobility recording"]
    write_manifest(out/"configuration.json",config)
    write_manifest(path,manifest)
    if config["mode"]=="validate":
        from validate_pipeline import ValidationRun

        validation=ValidationRun(ROOT,out,config,manifest,inputs_only=preflight_only)
        return validation.run(),out
    current="eligibility"
    deadline=time.monotonic()+config["resources"]["wall_limit_s"]
    python=ROOT/"sionna/.venv/bin/python"

    def record(name,status,**kwargs):
        record_phase(path,manifest,name,status,**kwargs)

    def capture_progress(diagnosis):
        nonlocal current
        phases=manifest["phases"]
        if phases["carla_init"]["status"]=="running" and "startup_wall_s" in diagnosis:
            record("carla_init","passed",validation={"startup_wall_s":diagnosis["startup_wall_s"]})
            current="map_load"
            record(current,"running")
        if (phases["map_load"]["status"]=="running"
                and diagnosis.get("readback") in {"byte_identical","byte_widening_reversed"}):
            record("map_load","passed",validation={"readback":diagnosis["readback"],
                    "xodr_sha256":diagnosis["xodr_sha256"],"ready_wall_s":diagnosis["map_ready_wall_s"]})
            current="mobility"
            record(current,"running")

    def perform(name,phase,*outputs,optional=False):
        record(name,"running")
        measurements=worker(phase,out,python,deadline,config)
        refs=file_refs(out,*outputs,f"logs/{phase}.log",f"logs/{phase}_resources.jsonl")
        if measurements["exit_code"] or measurements["code"]:
            code=measurements["code"] or ("missing_road_mesh" if phase=="geometry" and measurements["exit_code"]==2
                   else "optional_output_failed" if optional else "solver_failed")
            detail=measurements["detail"] or f"{phase} exited with {measurements['exit_code']}"
            record(name,"failed",artifacts=refs,measurements=measurements["measurements"],
                   error_code=code,detail=detail,optional=optional)
            return False
        record(name,"passed",artifacts=refs,measurements=measurements["measurements"])
        return True

    def optional_output(name):
        if not config["outputs"][name]["enabled"]:
            record(name,"skipped",validation={"reason":"disabled"})
            return
        try:
            if time.monotonic()>=deadline:
                raise PhaseFailure("resource_limit","Overall replay time budget elapsed")
            if name=="video":
                if config["outputs"]["video"].get("integration_version")==1:
                    integrated_video(out,manifest,config,spec,python,deadline)
                    return
                prepared=prepare_video(out,spec,frames)
                record(name,"failed",artifacts=file_refs(out,"video"),validation=prepared,
                       error_code="optional_output_unavailable",detail="Video prepared without rendering",optional=True)
                return
            if name=="radio_map":
                references=resolved_refs(config["replay"].get("radio_map_inputs",{}))
                if not references or not spec["stations"]:
                    raise PhaseFailure("optional_output_unavailable","Missing bound radio map reference or station")
                manifest["inputs"].update({f"radio_map_{k}":v for k,v in references.items()})
                write_manifest(out/"radio_map/inputs.json",references)
                if config["outputs"]["radio_map"].get("require_wp10_reference"):
                    record(name,"running")
                    output_step(out,manifest,name,"radio_map",python,deadline,config,"radio_map")
                    output_step(out,manifest,name,"radio_graphics",python,deadline,config,"radio_map")
                    raster=document(out/"radio_map/statistics.json")
                    record(name,"passed",artifacts=file_refs(out,"radio_map"),
                           validation={"cells":raster["cells"],"reference_passed":raster["comparison"]["passed"]})
                    return
            perform(name,name,name,optional=True)
        except (OSError,ValueError,TypeError,RuntimeError,KeyError,IndexError,PhaseFailure,
                subprocess.SubprocessError) as error:
            record(name,"failed",artifacts=file_refs(out,name,"logs"),optional=True,
                   error_code=getattr(error,"code","optional_output_failed"),detail=str(error))

    try:
        record(current,"running")
        spec=preflight(config,out)
        manifest["inputs"].update(spec["inputs"])
        manifest["inputs"]["catalog"]=config["replay"]["catalog"]
        manifest["inputs"].update(spec.get("live_inputs",{}))
        if "current_recording" in spec:
            manifest["inputs"].update({f"fresh_{k}":v for k,v in spec["current_recording"].items()})
            manifest["inputs"]["fresh_raw"]=config["replay"]["fresh_recording"]["raw"]
        eligibility_paths=["validation/eligibility.json","validation/fresh_recording_gate.json"]
        if not live:
            eligibility_paths+=["resolved.json","adapter.json"]
        record(current,"passed",artifacts=file_refs(out,*eligibility_paths))
        for current in MODES[config["mode"]][1:]:
            if current not in OPTIONAL_PHASES and time.monotonic()>=deadline:
                raise PhaseFailure("resource_limit","Overall replay time budget elapsed")
            if preflight_only and (live or current not in {"recording","pose_validation","coordinate_validation"}):
                record(current,"skipped",validation={"reason":"offline_preflight_only"})
                continue
            if current=="carla_init":
                from pipeline_simulation import acquire, acquisition_failure

                record(current,"running")
                raw,resources=acquire(ROOT,out,config,spec,deadline,on_progress=capture_progress)
                manifest["acquisition"]={"artifacts":raw,"resources":resources}
                diagnosis=document(Path(raw["diagnosis"]["path"])) if "diagnosis" in raw else {}
                supervision=document(Path(raw["supervisor"]["path"]))
                capture_progress(diagnosis)
                if "startup_wall_s" not in diagnosis:
                    raise PhaseFailure(acquisition_failure(supervision,diagnosis),str(diagnosis or supervision))
            elif current=="map_load":
                if diagnosis.get("readback") not in {"byte_identical","byte_widening_reversed"}:
                    raise PhaseFailure(acquisition_failure(supervision,diagnosis),str(diagnosis.get("error",supervision["stop"])))
            elif current=="mobility":
                if supervision["exit_code"] or supervision["stop"]!="runner_exited" or diagnosis["status"]!="completed":
                    raise PhaseFailure(acquisition_failure(supervision,diagnosis),str(diagnosis.get("error",supervision["stop"])))
                manifest["software_versions"]["carla"]=diagnosis["profile"]["carla_server"]
                record(current,"passed",artifacts=file_refs(out,"mobility/supervisor.json","mobility/resources.jsonl",
                       "mobility/server_snapshot.log","mobility/runner_snapshot.log"),measurements=resources)
            elif current=="recording":
                current_frames=(raw.get("frames") if live else
                                spec.get("current_recording",spec["inputs"])["frames"])
                if current_frames is None:
                    raise PhaseFailure("invalid_poses","The new mobility recording is missing")
                if live:
                    manifest["recording"]={"frames":current_frames,"source":"fresh_carla"}
                recorded=({str(Path(v["path"]).relative_to(out)):dict(v,path=str(Path(v["path"]).relative_to(out)))
                           for v in raw.values()} if live else None)
                record(current,"passed",validation={"recording":current_frames},artifacts=recorded)
            elif current=="pose_validation":
                if live:
                    from pipeline_simulation import bind_current, compare_to_history, evaluate_recording

                    verdict,new_frames=evaluate_recording(ROOT,spec,raw,
                        require_navigation=config["simulation"]["require_directed_navigation"])
                    proof_path=out/"validation/mobility_validation.json"
                    write_manifest(proof_path,verdict)
                    gate=verdict["recording_validation"]
                    manifest["recording"]["validation"]=gate
                    if not gate["passed"]:
                        raise PhaseFailure("mobility_criteria_failed",
                            "Fresh frames did not meet the mandatory mobility criteria")
                    comparison=compare_to_history(ROOT,spec,new_frames,verdict)
                    write_manifest(out/"analysis/mobility_comparison.json",comparison)
                    bind_current(spec,raw,file_identity(proof_path))
                    write_manifest(out/"resolved.json",spec)
                    write_manifest(out/"adapter.json",spec["adapter"])
                _,_,_,_,frames,observations=load_inputs(spec["adapter"])
                motion=config["mobility"]
                expected=motion["seconds"]*motion["rate_hz"]
                expected_ids={v["id"] for v in motion["vehicles"]}
                if (len(frames)!=expected or any(issues for _,issues in observations)
                        or any(set(cars)!=expected_ids for cars,_ in observations)):
                    raise PhaseFailure("invalid_poses","Incomplete or invalid frame and vehicle inventory")
                checked=dict(frames=len(frames),vehicles=config["vehicle_count"],
                             first_frame=frames[0]["frame"],last_frame=frames[-1]["frame"])
                if live:
                    checked.update(gate)
                record(current,"passed",validation=checked,artifacts=file_refs(out,"validation/mobility_validation.json",
                       "analysis/mobility_comparison.json","resolved.json","adapter.json") if live else None)
            elif current=="coordinate_validation":
                record(current,"passed",validation={k:spec["inputs"][k] for k in
                       ("transform","wp4_validation","antenna_measurement")})
            elif current=="antenna_geometry":
                probe=software_preflight(out,python)
                limits=config["resources"]
                if (probe["available_ram_kib"]<limits["minimum_available_ram_gib"]*1024**2
                        or probe["disk_free_bytes"]<1024**3 or max(g["free_mib"] for g in probe["gpus"])<2048):
                    raise PhaseFailure("resource_limit","Insufficient host RAM, disk space or GPU memory headroom")
                manifest["software_versions"].update(probe["software"])
                write_manifest(out/"validation/software.json",probe)
                if not perform(current,"geometry","geometry","validation/software.json"):
                    return (2 if manifest["phases"][current]["error"]["kind"]=="criteria_not_met" else 3),out
            elif current=="rsu":
                if not spec["stations"]:
                    record(current,"skipped",validation={"reason":"moving_endpoints_only"})
                else:
                    check=out/"geometry/rsu_validation.json"
                    if "current_recording" in spec and not document(check)["passed"]:
                        raise PhaseFailure("rsu_unsuitable","The bound RSU failed its road and building geometry checks")
                    write_manifest(out/"geometry/rsu.json",next(iter(spec["stations"].values())))
                    record(current,"passed",artifacts=file_refs(out,"geometry/rsu.json","geometry/rsu_validation.json"))
            elif current=="channels":
                if not perform(current,"channels","channels"):
                    return 3,out
            elif current=="statistics":
                record(current,"running")
                stats=validate_statistics(out,spec,frames,manifest["phases"]["channels"]["measurements"])
                if live:
                    from pipeline_simulation import generated_replay

                    write_manifest(out/"replay_configuration.json",
                                   generated_replay(config,raw,spec["current_recording"]["report"]))
                record(current,"passed",artifacts=file_refs(out,"analysis/statistics.json",
                       "analysis/reference_comparison.json","analysis/channel_validation.json",
                       "replay_configuration.json"),validation={
                       "reference_passed":stats.get("reference_passed"),"rows":stats["global_statistics"]["rows"],
                       "scope":("historical_reference_match" if spec["reference_profile"] else
                                "experimental_current_run_metrics_only")})
            elif current in OPTIONAL_PHASES:
                optional_output(current)
    except (OSError,ValueError,RuntimeError,TypeError,KeyError,IndexError,PhaseFailure,
            subprocess.SubprocessError,KeyboardInterrupt) as error:
        code=getattr(error,"code","missing_artifact" if isinstance(error,FileNotFoundError) else
                   "incompatible_hash" if current in {"eligibility","recording","coordinate_validation"}
                   else "invalid_poses" if current=="pose_validation" else
                   "carla_initialization_failed" if current in {"carla_init","map_load"} else "solver_failed")
        diagnostic_paths=["validation","logs","analysis",current]
        if live and current in {"carla_init","map_load","mobility","recording","pose_validation"}:
            diagnostic_paths+=["mobility/supervisor.json","mobility/resources.jsonl",
                               "mobility/server_snapshot.log","mobility/runner_snapshot.log"]
            diagnostic_paths.extend(str(Path(v["path"]).relative_to(out)) for v in
                                    manifest.get("acquisition",{}).get("artifacts",{}).values())
        record(current,"failed",artifacts=file_refs(out,*diagnostic_paths),
               error_code=code,detail=str(error))
        print(f"{current}: {error}",file=sys.stderr)
        return (3 if manifest["phases"][current]["error"]["kind"]=="technical_error" else 2),out
    if live and not preflight_only and config["outputs"]["video"].get("integration_version")==1:
        try:
            result=verify_complete_output(out,manifest,frames)
            write_manifest(out/"analysis/full_run.json",result)
            manifest["final_verification"]={"passed":result["passed"],"artifact":file_identity(out/"analysis/full_run.json",out)}
        except (OSError,ValueError,TypeError,KeyError,PhaseFailure) as error:
            manifest.update(status="completed_with_warnings",outcome="limited_success",
                            final_verification={"passed":False,"error":str(error)})
        write_manifest(path,manifest)
    return (4 if manifest["status"]=="completed_with_warnings" else 0),out


VIDEO_STAGE_DIRECTORIES = {
    "video_capture": ("video/capture",),
    "video_overlays": ("video/overlays","video/samples.json"),
    "video_map_frames": ("video/map_frames","video/map_frames.json"),
    "video_encoding": ("video/mp4","video/encoding.json"),
    "video_validation": ("video/decoded","video/validation.json"),
}


def resume_video(out, rss_limit):
    """Retry only failed media stages using the already validated recording and channels."""
    manifest_path=out/"run_manifest.json"
    manifest=document(manifest_path)
    if (manifest["mode"]!="simulate" or manifest["phases"]["video"]["status"]!="optional_failed"
            or manifest["phases"]["radio_map"]["status"]!="passed"):
        raise PhaseFailure("invalid_configuration","Resume requires a failed video and completed reference radio map")
    spec=document(out/"resolved.json")
    _,_,_,_,frames,_=load_inputs(spec["adapter"])
    verify_complete_output(out,manifest,frames)
    config=json.loads((out/"configuration.json").read_text())
    if rss_limit is not None:
        if not math.isfinite(rss_limit) or not 1<=rss_limit<=16:
            raise PhaseFailure("invalid_configuration","The video-only RSS cap must be between 1 and 16 GiB")
        config["outputs"]["video"]["capture_max_rss_gib"]=rss_limit
    phase=manifest["phases"]["video"]
    steps=phase.get("subphases",{})
    if (steps.get("video_capture",{}).get("status")!="passed"
            and (out/"video/capture/rgb_index.jsonl").exists()):
        raise PhaseFailure("optional_output_unavailable","An indexed capture must be reviewed before any new visual replay")
    archive=Path(tempfile.mkdtemp(prefix="video_attempt_",dir=out))
    shutil.copyfile(manifest_path,archive/"run_manifest.json")
    summary=out/"analysis/full_run.json"
    if summary.is_file():
        (archive/"analysis").mkdir()
        shutil.copyfile(summary,archive/"analysis/full_run.json")
    for name,locations in VIDEO_STAGE_DIRECTORIES.items():
        if steps.get(name,{}).get("status") in {"failed","running"}:
            for entry in (*locations,f"logs/{name}.log",f"logs/{name}_resources.jsonl"):
                source=out/entry
                if source.exists():
                    destination=archive/entry
                    destination.parent.mkdir(parents=True,exist_ok=True)
                    source.rename(destination)
    phase.update(status="pending",artifacts={})
    for key in ("error","started_at","finished_at"):
        phase.pop(key,None)
    manifest["outputs"].pop("video",None)
    manifest.update(status="running",outcome=None,finished_at=None,final_verification=None)
    manifest.setdefault("video_recovery_attempts",[]).append(dict(archived=archive.name,
                     video_rss_gib=config["outputs"]["video"].get("capture_max_rss_gib"),
                     recording_sha256=manifest["recording"]["frames"]["sha256"],started_at=utc_now()))
    write_manifest(manifest_path,manifest)
    try:
        integrated_video(out,manifest,config,spec,ROOT/"sionna/.venv/bin/python",
                         time.monotonic()+config["resources"]["wall_limit_s"],resume=True)
        outcome=verify_complete_output(out,manifest,frames)
    except (OSError,ValueError,TypeError,RuntimeError,KeyError,PhaseFailure,subprocess.SubprocessError) as error:
        if manifest["status"]=="running":
            record_phase(manifest_path,manifest,"video","failed",optional=True,
                         error_code=getattr(error,"code","optional_output_failed"),detail=str(error),
                         artifacts=file_refs(out,"video","video/mp4"))
        manifest.update(status="completed_with_warnings",outcome="limited_success",
                        final_verification={"passed":False,"error":str(error)})
        write_manifest(manifest_path,manifest)
        print(error,file=sys.stderr)
        return 4
    write_manifest(out/"analysis/full_run.json",outcome)
    manifest["final_verification"]={"passed":outcome["passed"],"artifact":file_identity(out/"analysis/full_run.json",out)}
    write_manifest(manifest_path,manifest)
    return 0 if outcome["passed"] else 4


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config",type=Path,nargs="?")
    parser.add_argument("--results",type=Path,default=ROOT/"results/pipeline_replays")
    parser.add_argument("--preflight-only",action="store_true")
    parser.add_argument("--resume-video",type=Path,metavar="RUN")
    parser.add_argument("--video-rss-limit-gib",type=float)
    args=parser.parse_args()
    if args.resume_video:
        if args.config is not None or args.preflight_only:
            parser.error("--resume-video takes an existing run, not a new scenario")
        try:
            return resume_video(args.resume_video.resolve(),args.video_rss_limit_gib)
        except (OSError,ValueError,KeyError,PhaseFailure) as error:
            print(error,file=sys.stderr)
            return 2
    if args.config is None or args.video_rss_limit_gib is not None:
        parser.error("Provide a scenario configuration or --resume-video")
    code,_=run(args.config,args.results,preflight_only=args.preflight_only)
    return code


if __name__=="__main__":
    sys.exit(main())
