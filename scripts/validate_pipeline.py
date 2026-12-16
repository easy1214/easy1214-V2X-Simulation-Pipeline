"""Orchestrate bounded map validation using the standalone WP1/WP2 adapters."""

from contextlib import contextmanager
from copy import deepcopy
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

from analyze_transfer_map import bind, load_plan, make_analysis, osm_inventory, plan_cases
from assess_map_suitability import LIMITATIONS, add_case, assess, build_inventory, human_report, make_requests
from experimental_map_validation import PASSED, profile_key
from map_manifest import file_identity, read_xml, write_manifest
from pipeline_contract import PhaseFailure, digest_ok, positive, record_phase, scenario_config
from prepare_map import archive_osm, convert_map, generate_scene
from run_transfer_mobility import campaign_profile, read_rows, run_campaign, wait_until_server_free
from suitability_evidence import document, same, verified
from supervise_map_validation import gpu_usage, memory_sample, stop_owned, supervise as supervise_reference
from validate_transfer_world import supervise as supervise_static

PROFILES = {"static", "bounded_mobility", "evidence_reassessment"}
STATIC_KEYS = ("osm", "xodr", "scene", "manifest", "graph", "carla", "scene_load")


class ValidationFailure(Exception):
    def __init__(self, code, detail):
        super().__init__(detail)
        self.code = code


def check_options(config):
    options = config.get("validation", {})
    if not isinstance(options, dict) or options.get("profile") not in PROFILES:
        raise ValidationFailure("invalid_configuration", "Choose a validate profile in validation.profile")
    profile = options["profile"]
    if type(options.get("shoulders", False)) is not bool:
        raise ValidationFailure("invalid_configuration", "Shoulders must be explicitly true or false")
    if type(options.get("local_osm_only", False)) is not bool:
        raise ValidationFailure("invalid_configuration", "Local OSM scene import must be true or false")
    if options.get("recovery", False) is not False:
        raise ValidationFailure("invalid_configuration", "Recovery is disabled for validation")
    if any(v["enabled"] for v in config["outputs"].values()):
        raise ValidationFailure("invalid_configuration", "Channel, replay visualization and video outputs are outside validate")
    if profile == "evidence_reassessment" and not options.get("catalog"):
        raise ValidationFailure("missing_artifact", "Reassessment requires a hash-pinned evidence catalog")
    if options.get("catalog") and (config["map"]["identity"] is None or profile=="static"):
        raise ValidationFailure("invalid_configuration", "Archive reuse requires a pinned complete map identity and a reuse profile")
    if options.get("source_sha256") is not None and not digest_ok(options["source_sha256"]):
        raise ValidationFailure("invalid_configuration", "Invalid OSM input SHA-256")
    if "frozen_plan" in options:
        from frozen_transfer_campaign import check_options as check_frozen

        check_frozen(config)
    if profile == "bounded_mobility":
        budget = config["validation_budget"]
        step = options.get("step_s", .05)
        if (not positive(step) or not .01<=step<=.1 or budget["trial_seconds"] > 60
                or not math.isclose(budget["trial_seconds"]/step, round(budget["trial_seconds"]/step))
                or type(options.get("seed", 202605)) is not int
                or not positive(options.get("minimum_distance_m",300.))):
            raise ValidationFailure("invalid_configuration", "Invalid single-vehicle duration, step, seed or distance criterion")
        independent = budget["max_trials"]-budget["max_repeats"]
        if not 1<=independent<=8 or budget["max_trials"]>12 or budget["max_repeats"]>4:
            raise ValidationFailure("validation_budget_exceeded", "At most eight discovery drives and four repeats")
        if options.get("reference_case"):
            if (not options.get("catalog") or independent!=1 or budget["max_repeats"]>1
                    or step!=.05 or budget["trial_seconds"]!=60
                    or options.get("minimum_distance_m",300.)!=300.):
                raise ValidationFailure("validation_budget_exceeded",
                                        "Frozen reference uses its original 60 s and 0.05 s profile and at most one repeat")
    elif options.get("reference_case") or options.get("checkpoint"):
        raise ValidationFailure("invalid_configuration", "Physical test inputs belong to bounded_mobility")
    if options.get("checkpoint") and (options.get("reference_case") or config["map"]["identity"] is None):
        raise ValidationFailure("invalid_configuration", "Checkpoint planning requires a pinned map and open discovery plan")


def resource_summary(path):
    if not path.is_file():
        return {}
    samples = [json.loads(line) for line in path.read_text().splitlines()]
    if not samples:
        return {}
    free = [s["disk_free_bytes"] for s in samples if "disk_free_bytes" in s]
    gpu = [v for s in samples for v in (s.get("gpu_total_mib") or [])]
    return dict(samples=len(samples), min_ram_kib=min(s["host_available_kib"] for s in samples),
                peak_rss_kib=max(s.get("rss_kib",s.get("server_rss_kib",0)+s.get("client_rss_kib",0))
                                 for s in samples),
                min_disk_bytes=min(free,default=None), peak_gpu_total_mib=max(gpu,default=None))


@contextmanager
def carla_slot():
    """Exclude overlapping starts by the shared entry point on this host."""
    lock = Path(f"/tmp/v2x_pipeline_carla_{os.getuid()}.lock")
    with lock.open("a") as stream:
        try:
            fcntl.flock(stream,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValidationFailure("carla_initialization_failed","Another pipeline owns the CARLA slot") from error
        yield


def guarded(command, root, log, resources, deadline):
    free,_=memory_sample((-1,))
    if (time.monotonic()>=deadline or free<resources["minimum_available_ram_gib"]*1024**2
            or shutil.disk_usage(log.parent).free<1024**3):
        raise ValidationFailure("resource_limit",f"No launch headroom for {log.name}")
    with log.open("ab") as stream, log.with_suffix(".jsonl").open("a",buffering=1) as trace:
        p = subprocess.Popen(command,cwd=root,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True,
                             env=dict(os.environ,MPLBACKEND="Agg",PYTHONDONTWRITEBYTECODE="1"))
        try:
            while p.poll() is None:
                free,rss = memory_sample((p.pid,))
                disk = shutil.disk_usage(log.parent).free
                trace.write(json.dumps(dict(host_available_kib=free,rss_kib=rss,
                                           disk_free_bytes=disk,gpu_total_mib=gpu_usage()))+"\n")
                if (time.monotonic()>=deadline or free<resources["minimum_available_ram_gib"]*1024**2
                        or rss>resources["max_owned_rss_gib"]*1024**2 or disk<1024**3):
                    raise ValidationFailure("resource_limit",f"Wall, memory or disk budget reached in {log.name}")
                time.sleep(.5)
            if p.returncode:
                raise subprocess.CalledProcessError(p.returncode,command)
        finally:
            if p.poll() is None:
                stop_owned(p)


def checkpoint_hints(root, reference, identity, settings):
    if not reference:
        return set(),set()
    value = document(verified(root,reference))
    profile = value["profile"]
    if (value.get("schema_version")!=1 or profile["identity"]!=identity
            or profile_key(profile)!=value["profile_sha256"]
            or any(profile.get(key)!=expected for key,expected in settings.items())):
        raise ValidationFailure("incompatible_hash","Mobility checkpoint belongs to other map bytes or physics settings")
    from transfer_mobility_evidence import finalize_status

    measured=deepcopy(value)
    finalize_status(measured)
    if measured["excluded_edges"]!=value["excluded_edges"]:
        raise ValidationFailure("incompatible_hash","Checkpoint exclusions lack the declared experimental evidence")
    positive_edges = {key for key,edge in measured["edges"].items() if edge["mobility_status"]==PASSED}
    return positive_edges,set(measured["excluded_edges"])


def frozen_case(inventory, options):
    selected = next((case for case in inventory["cases"]
                     if case["mobility"]["configuration_id"]==options["reference_case"]),None)
    if (not selected or selected["vehicle_count"]!=1 or selected["outcome"]!="mobility_validated"
            or selected["mobility"]["navigation_mode"]!="validated_random_windows"):
        raise ValidationFailure("insufficient_mobility","A suitable frozen single-vehicle reference is required")
    return selected


def reference_observations(trial, paths, rows, plan):
    """Derive local evidence under the same interval rules as the transfer campaign."""
    from corridor_evidence import observations
    from transfer_mobility_evidence import classify_trial

    files=paths["diagnosis"].parent
    graph=document(files.parent/"static.json")["edges"]
    for edge in graph.values():
        edge.setdefault("geometric_features",edge["geometric_flags"])
    collision_file=files/"collisions.jsonl"
    collisions,truncated=read_rows(collision_file)
    diagnostic=document(paths["diagnosis"])
    # A frozen navigation reference has no prescribed target connection.
    case={"path":[],"target_edge":None}
    summary=classify_trial(rows,collisions,diagnostic,case,plan,graph)
    data=dict(id=trial["id"],case=case,summary=summary,
              collisions=file_identity(collision_file) if collision_file.is_file() and not truncated else None)
    return observations(rows,data,graph)


def make_fresh_catalog(out, identity, source):
    def ref(name):
        return file_identity(out/name,out)
    manifest = document(out/"map/map_manifest.json")
    files = dict(osm=ref("map/map.osm"),xodr=ref("map/"+manifest["carla_load"]["selected"]["path"]),
                 scene=ref("map/"+manifest["sionna_scene"]["xml"]["path"]),manifest=ref("map/map_manifest.json"),
                 graph=ref("topology/analysis.json"),carla=ref("map/static_world.json"),
                 scene_load=ref("validation/scene_load.json"))
    coords = ("scene","transform") if (out/"coordinates/candidate_transform.json").exists() else ()
    if coords:
        files["transform"]=ref("coordinates/candidate_transform.json")
    return dict(schema_version=1,map_name=source.stem,identity=identity,static_kind="modern",
                static_files=list(STATIC_KEYS),coordinate_files=list(coords),files=files,cases=[],observations={})


class ValidationRun:
    def __init__(self, root, out, config, manifest, *, inputs_only=False):
        self.root, self.out, self.config, self.manifest = root,out,config,manifest
        self.options = config.get("validation", {})
        self.resources = config["resources"]
        self.budget = config["validation_budget"]
        self.inputs_only = inputs_only
        self.map_dir = out/"map"
        self.path = out/"run_manifest.json"
        self.deadline = time.monotonic()+self.resources["wall_limit_s"]
        self.current = "input"
        self.catalog = self.inventory = self.candidate = None
        self.trials = []
        self.probe_files = {}
        self.source = None
        self.report_data = None
        self.profile = self.options.get("profile") if isinstance(self.options,dict) else None
        self.frozen_reference = isinstance(self.options,dict) and bool(self.options.get("reference_case"))
        self.frozen_discovery = isinstance(self.options,dict) and "frozen_plan" in self.options

    def files(self,*paths):
        names = {}
        for path in paths:
            item = self.out/path
            entries = sorted(item.rglob("*")) if item.is_dir() else [item]
            for entry in entries:
                if entry.is_file():
                    names[str(entry.relative_to(self.out))]=file_identity(entry,self.out)
        return names

    def phase(self, name, action=None, *, skip=None, paths=(), trace=None):
        self.current = name
        if skip:
            record_phase(self.path,self.manifest,name,"skipped",validation={"reason":skip})
            return
        if time.monotonic()>=self.deadline:
            raise ValidationFailure("resource_limit","Overall wall-clock budget elapsed")
        record_phase(self.path,self.manifest,name,"running")
        summary = action() if action else None
        refs = self.files(*paths)
        measurements = resource_summary(self.out/trace) if trace else None
        record_phase(self.path,self.manifest,name,"passed",validation=summary,
                     artifacts=refs,measurements=measurements)

    def input(self):
        check_options(self.config)
        self.source = (self.root/self.config["map"]["osm_input"]).resolve()
        source_ref = file_identity(self.source)
        pinned = self.config["map"]["identity"]
        if pinned and source_ref["sha256"]!=pinned["osm"] or (
                self.options.get("source_sha256",source_ref["sha256"])!=source_ref["sha256"]):
            raise ValidationFailure("incompatible_hash","OSM input differs from its pinned SHA-256")
        try:
            integrity = osm_inventory(read_xml(self.source,"osm"))
        except (ValueError,TypeError,KeyError) as error:
            raise ValidationFailure("invalid_osm",str(error)) from error
        if not integrity["counts"]["way"]:
            raise ValidationFailure("invalid_osm","OSM input has no ways")
        self.manifest["inputs"]["osm"]=source_ref
        if self.options.get("checkpoint"):
            self.manifest["inputs"]["checkpoint"]=file_identity(verified(self.root,self.options["checkpoint"]))
        if self.options.get("catalog"):
            path = verified(self.root,self.options["catalog"])
            self.catalog = document(path)
            same(self.catalog["identity"],pinned,"Evidence catalog belongs to another map")
            self.manifest["inputs"]["evidence_catalog"]=file_identity(path)
            self.catalog_root = path.parent if self.catalog.get("paths_relative_to_catalog") else self.root
        if self.frozen_discovery:
            from frozen_transfer_campaign import admit, resume_source

            self.sealed_plan, self.sealed_graph, sealed_binding = admit(self.root,self.config)
            self.manifest["inputs"].update(frozen_plan=file_identity(self.sealed_plan),
                                           frozen_binding=file_identity(sealed_binding),
                                           frozen_graph=file_identity(self.sealed_graph))
            if self.options.get("resume_from"):
                self.resume_mobility, elapsed, appended = resume_source(self.root,self.config,document(self.sealed_plan))
                self.deadline -= elapsed
                self.manifest["inputs"]["resume_from"]=file_identity(self.resume_mobility.parent/"run_manifest.json")
                self.manifest["prior_campaign_wall_s"] = elapsed
                self.manifest["resume_console_appends"] = appended
        write_manifest(self.out/"validation/osm_integrity.json",integrity)
        return {"integrity":integrity["counts"],"profile":self.profile,"budget":self.budget}

    def command(self, name):
        return lambda args: guarded(args,self.root,self.out/"logs"/f"{name}.log",self.resources,self.deadline)

    def snapshot_map(self,name):
        shutil.copyfile(self.map_dir/"map_manifest.json",self.out/"validation"/f"{name}_map.json")

    def archive(self):
        self.map_dir.mkdir()
        archive_osm(self.source,self.map_dir,self.options.get("shoulders",False))
        same(file_identity(self.map_dir/"map.osm")["sha256"],self.manifest["inputs"]["osm"]["sha256"],
             "OSM changed between inspection and archive")
        self.snapshot_map("archive")

    def convert(self):
        convert_map(self.map_dir,self.command("convert"),audit=True)
        self.snapshot_map("convert")

    def scene(self):
        generate_scene(self.map_dir,self.command("scene"),audit=True,
                       local_osm_only=self.options.get("local_osm_only",False))
        self.scene_readiness()

    def scene_readiness(self):
        scene = self.map_dir/"sionna_scene/osm_sionna_scene.xml"
        python = self.root/"sionna/.venv/bin/python"
        command = (
            "import json,sys; import mitsuba as mi; mi.set_variant('llvm_ad_rgb'); import sionna.rt as rt; "
            "s=rt.load_scene(sys.argv[1],merge_shapes=False); "
            "open(sys.argv[2],'x').write(json.dumps(dict(status='loaded',objects=len(s.objects),"
            "version=rt.__version__,variant=mi.variant())))")
        target = self.out/"validation/scene_load.json"
        self.command("scene_readiness")([python,"-c",command,scene,target])
        self.manifest["software_versions"]["sionna_rt"]=document(target)["version"]
        self.snapshot_map("scene")

    def map_manifest(self):
        identity = {k.removesuffix("_sha256"):v for k,v in bind(self.map_dir).items()}
        expected = self.config["map"]["identity"]
        if expected is not None:
            same(identity,expected,"Generated map differs from the requested identity")
        self.manifest["map_identity"]=identity
        write_manifest(self.out/"validation/map_identity.json",identity)
        return identity

    def archived(self):
        self.inventory = build_inventory(self.catalog_root,self.catalog)
        self.manifest["map_identity"]=self.inventory["identity"]
        write_manifest(self.out/"validation/inventory.json",self.inventory)
        issues = self.inventory["issues"]
        if self.inventory["static"]["status"]=="technical_error":
            raise ValidationFailure("upstream_technical_error","Archived static checks record a technical failure")
        if any(i["scope"]=="static" for i in issues):
            raise ValidationFailure("missing_artifact" if any(i["kind"]=="missing" for i in issues
                                                              if i["scope"]=="static") else "incompatible_hash",issues)
        # Reject foreign or tampered historical evidence before it can affect the decision.
        if any(i["kind"]=="incompatible" for i in issues):
            raise ValidationFailure("incompatible_hash",issues)
        refs=self.catalog["files"]
        for key in self.catalog["static_files"]:
            self.manifest["inputs"][f"static_{key}"]=file_identity(verified(self.catalog_root,refs[key]))
        if self.profile=="bounded_mobility" and not self.frozen_reference:
            if self.catalog["static_kind"]!="modern":
                raise ValidationFailure("incompatible_hash","Discovery needs a compatible modern static analysis")
            self.map_dir=verified(self.catalog_root,refs["manifest"]).parent
            same(bind(self.map_dir),{k+"_sha256":v for k,v in self.inventory["identity"].items()},
                 "Reused map directory differs from the static catalog")
            graph=verified(self.catalog_root,refs["graph"])
            same(verified(self.catalog_root,refs["carla"]),self.map_dir/"static_world.json",
                 "Physical campaign requires the static CARLA check belonging to this map directory")
            (self.out/"topology").mkdir()
            shutil.copyfile(graph,self.out/"topology/analysis.json")
            self.analysis=document(graph)
        return {"static":self.inventory["static"]["status"],"evidence_issues":issues}

    def static_world(self):
        with carla_slot():
            wait_until_server_free()
            try:
                supervise_static(self.map_dir,self.root/"carla",startup_timeout=self.resources["startup_timeout_s"],
                                 deadline=self.deadline,minimum_ram=self.resources["minimum_available_ram_gib"],
                                 maximum_rss=self.resources["max_owned_rss_gib"])
            except TimeoutError as error:
                raise ValidationFailure("resource_limit",error) from error
            except RuntimeError as error:
                if (self.map_dir/"startup_failure.json").exists():
                    raise ValidationFailure("carla_startup_timeout",error) from error
                raise
        world = document(self.map_dir/"static_world.json")
        # CARLA's navigation builder can append to the server log after the RPC checks.
        # Register an immutable phase snapshot and keep the raw log in the map directory.
        for role in ("server","worker"):
            shutil.copyfile(self.map_dir/f"static_{role}.log",self.out/"logs"/f"carla_static_{role}.log")
        self.manifest["software_versions"]["carla"]=world["version"]
        if world["live_only"] or world["offline_only"]:
            raise ValidationFailure("incompatible_hash","Live Driving graph differs from offline graph")
        return {"readback":world["readback"],"live_edges":world["live_edges"],"spawnpoints":world["spawnpoints"]}

    def topology(self):
        _, self.analysis = make_analysis(self.map_dir,self.out/"topology")
        graph=self.analysis["inventory"]
        world=document(self.map_dir/"static_world.json")
        if graph["raw_driving_topology"]!=world["live_edges"]:
            raise ValidationFailure("incompatible_hash","Analysis graph does not match CARLA topology")
        return dict(lanes=len(graph["lanes"]),directed_edges=len(graph["edges"]),
                    weak_component_sizes=graph["network"]["weak_component_sizes"],
                    strong_components=len(graph["assessment"]["policies"]["baseline"]["strong_components"]),
                    lanes_reaching_cycle=len(graph["network"]["lanes_reaching_cycle"]),
                    branching_lanes=sum(lane["out_degree"]>1 for lane in graph["lanes"].values()))

    def geometry_risk(self):
        inventory=self.analysis["inventory"]
        counts=document(self.map_dir/"static_world.json")["ray_counts"]
        if not counts.get("hit") or counts.get("error"):
            return self.unavailable_plan("missing_road_mesh")
        flags={k:e["geometric_features"] for k,e in inventory["edges"].items() if e["geometric_features"]}
        incomplete={k:dict(types=lane["geometry_types"],coverage=lane["curvature_coverage"])
                    for k,lane in inventory["lanes"].items() if lane["curvature_coverage"]!="reference_line_and_arc"}
        write_manifest(self.out/"validation/geometric_risks.json",dict(identity=self.analysis["identity"],
                       marked_edges=flags,rules=self.analysis["rules"],
                       incomplete_curvature_coverage=incomplete,
                       interpretation="static_hints_only"))
        return {"marked_edges":len(flags),"observed_mobility_failures":0}

    def mesh(self):
        world=document(self.map_dir/"static_world.json")
        counts=world["ray_counts"]
        return dict(counts=counts,samples=len(world["rays"]),interpretation="pointwise_static_support")

    def coordinates(self):
        if self.options.get("shoulders",False):
            return {"status":"not_validated","reason":"coordinate preparation applies to the base road geometry"}
        python=self.root/"sionna/.venv/bin/python"
        out=self.out
        command=(
            "import sys; from pathlib import Path; sys.path[:0]=['sionna','scripts']; "
            "import mitsuba as mi; mi.set_variant('llvm_ad_rgb'); "
            "from prepare_transfer_coordinates import prepare,atlas; "
            "run,analysis,out=map(Path,sys.argv[1:]); "
            "transform,scene,landmarks=prepare(run,run/'sionna_scene',out,same_export=True); "
            "atlas(analysis,transform,scene,landmarks,out,include_plan=False)")
        try:
            self.command("coordinate_preparation")([python,"-c",command,self.map_dir,out/"topology",out/"coordinates"])
        except subprocess.CalledProcessError:
            # Candidate geometry is an independent scientific check. Static map suitability is still useful.
            return {"status":"candidate_unavailable","reason":"see coordinate_preparation.log"}
        c=document(out/"coordinates/candidate_transform.json")
        return {"status":c["status"],"landmarks":c["matching_junctions"],"road_hits":c["road_hits"]}

    def plan(self, *, preview=False):
        if self.frozen_discovery:
            same(self.inventory["static"]["status"],"statically_suitable","Archived static gate failed")
            target = self.out/"topology/test_plan.json"
            shutil.copyfile(self.sealed_plan,target)
            same(file_identity(target)["sha256"],self.manifest["inputs"]["frozen_plan"]["sha256"],
                 "Copied plan does not match the reviewed bytes")
            plan = load_plan(self.map_dir,self.out/"topology")
            return {"status":"frozen_for_execution","planned_independent":len(plan["discovery"]),
                    "maximum_trials":plan["max_runs"],"sha256":file_identity(target)["sha256"]}
        if self.frozen_reference:
            self.candidate=frozen_case(self.inventory,self.options)
            vehicle=self.candidate["mobility"]["vehicles"][0]
            key="report"
            ref=self.candidate["artifacts"][key]
            self.probe_files={"xodr":file_identity(verified(self.catalog_root,self.catalog["files"]["xodr"])),
                              "checkpoint":file_identity(verified(self.catalog_root,ref))}
            self.manifest["inputs"].update(self.probe_files)
            plan=dict(identity=self.inventory["identity"],strategy="frozen_random_windows",
                      reference=self.options["reference_case"],budget=self.budget,vehicle=vehicle,
                      step_s=.05,seconds=60,minimum_distance_m=300,repeat_policy="repeat only a completed success",
                      recovery=False,**self.probe_files)
            write_manifest(self.out/"validation/test_plan.json",plan)
            return {"planned_independent":1,"maximum_trials":self.budget["max_trials"]}
        inventory=self.analysis["inventory"]
        has_start=any(x["eligible"] for x in inventory["assessment"]["candidates"].values())
        if not has_start:
            return self.unavailable_plan("no_eligible_start")
        step=self.options.get("step_s",.05)
        seconds=self.budget["trial_seconds"]
        independent=4 if preview else self.budget["max_trials"]-self.budget["max_repeats"]
        positive,excluded=checkpoint_hints(self.root,self.options.get("checkpoint"),self.analysis["identity"],
            dict(step_s=step,vehicle="vehicle.tesla.model3",speed_kmh=30,recovery=False,
                 shoulders=self.options.get("shoulders",False),carla_version=document(self.map_dir/"static_world.json")["version"],
                 generation_parameters=document(self.map_dir/"map_manifest.json")["carla_load"]["parameters"]))
        try:
            plan=plan_cases(inventory,self.analysis["identity"],seed=self.options.get("seed",202605),
                            limit=independent,positive_edges=positive,excluded_edges=excluded)
        except ValueError as error:
            return self.unavailable_plan("insufficient_reachability",str(error))
        max_repeats=self.budget["max_repeats"]
        plan.update(max_runs=self.budget["max_trials"],seconds=seconds,step_s=step,
                    minimum_distance_m=self.options.get("minimum_distance_m",300.),
                    expected_frames=round(seconds/step),ready_timeout_s=self.resources["startup_timeout_s"],
                    per_case_wall_s=self.resources["startup_timeout_s"]+95,
                    batch_wall_s=self.resources["wall_limit_s"],frame_timeout_s=self.resources["frame_timeout_s"],
                    minimum_host_available_gib=self.resources["minimum_available_ram_gib"],
                    maximum_owned_rss_gib=self.resources["max_owned_rss_gib"],
                    analysis_sha256=file_identity(self.out/"topology/analysis.json")["sha256"],
                    allowed_edge_ids=sorted(set(inventory["edges"])-excluded),
                    initial_evidence=dict(positive_edges=sorted(positive),excluded=sorted(excluded)),
                    planner_seed=self.options.get("seed",202605))
        plan["repeat_rules"].update(problem_max=max_repeats//2,success_max=max_repeats-max_repeats//2)
        write_manifest(self.out/"topology/test_plan.json",plan)
        return {"planned_independent":len(plan["discovery"]),"maximum_trials":plan["max_runs"],
                "status":"preview_only" if preview else "frozen_for_execution"}

    def unavailable_plan(self, reason, detail=None):
        self.plan_reason=reason
        write_manifest(self.out/"validation/test_plan.json",dict(status="unavailable",reason=reason,detail=detail))
        return {"status":"criteria_not_met","reason":reason}

    def run_reference(self):
        plan=document(self.out/"validation/test_plan.json")
        with carla_slot():
            for index in range(self.budget["max_trials"]):
                if time.monotonic()>=self.deadline:
                    raise ValidationFailure("resource_limit","Budget exhausted before next physical trial")
                wait_until_server_free()
                name=f"fresh_{index+1:02d}"
                folder=self.out/"mobility"/name
                folder.mkdir(parents=True)
                self.trials.append({"id":name,"status":"started"})
                write_manifest(self.out/"mobility/progress.json",{"attempts":self.trials})
                args=SimpleNamespace(xodr=Path(plan["xodr"]["path"]), reuse=Path(plan["checkpoint"]["path"]),
                    results=folder,carla_dir=self.root/"carla",trials=1,seeds=[plan["vehicle"]["seed"]],
                    frozen_checkpoint=True,diagnose_frame_stall=False,skip_intent_probe=False,pilot_plan=None,
                    wall_seconds=min(self.resources["startup_timeout_s"]+95,self.deadline-time.monotonic()),
                    frame_timeout=self.resources["frame_timeout_s"],run_limits=self.resources)
                for key in ("xodr","checkpoint"):
                    same(file_identity(getattr(args,"reuse" if key=="checkpoint" else "xodr")),plan[key],
                         f"Frozen {key} changed before new trial")
                exit_code=supervise_reference(args)
                outcome=document(folder/"supervisor.json")
                entry=dict(id=name,exit_code=exit_code,supervision=outcome,
                           resources=resource_summary(folder/"resources.jsonl"),status="technical_error")
                run=next(folder.glob("wp26_validation_*"),None)
                if run and (run/"validation.json").exists():
                    data=document(run/"validation.json")
                    if len(data.get("iterations",[]))==1:
                        trial,=data["iterations"]
                        files=dict(report=file_identity(run/"validation.json"),frames=file_identity(run/"iteration_000/frames.jsonl"),
                                   diagnosis=file_identity(run/"iteration_000/diagnosis.json"))
                        entry.update(files=files,status="success" if trial["acceptance"]["success"] else "criteria_not_met",
                                     outcome=trial["acceptance"])
                if exit_code or outcome["stop"]!="runner_exited":
                    entry["status"]="technical_error"
                self.trials[-1]=entry
                write_manifest(self.out/"mobility/progress.json",{"attempts":self.trials})
                if entry["status"]!="success":
                    break
        return {"executed":len(self.trials),"outcomes":[t["status"] for t in self.trials]}

    def run_mobility(self):
        if self.frozen_reference:
            return self.run_reference()
        plan=load_plan(self.map_dir,self.out/"topology")
        artifact=document(self.out/"topology/analysis.json")
        profile=campaign_profile(self.map_dir,self.out/"topology",artifact,plan)
        guard = None
        if self.frozen_discovery:
            from frozen_transfer_campaign import admit, check_attempt

            profile["binding_sha256"] = self.manifest["inputs"]["frozen_binding"]["sha256"]

            def guard(case,repeated,attempts):
                try:
                    pinned_plan,pinned_graph,_ = admit(self.root,self.config)
                    for source,name in ((pinned_plan,"test_plan.json"),(pinned_graph,"analysis.json")):
                        same(file_identity(self.out/"topology"/name)["sha256"],file_identity(source)["sha256"],
                             f"Campaign snapshot does not match the reviewed {name}")
                    same(load_plan(self.map_dir,self.out/"topology"),plan,"Trial plan differs from its reviewed bytes")
                    check_attempt(plan,case,repeated,attempts)
                except (OSError,ValueError,TypeError,KeyError) as error:
                    raise ValidationFailure("incompatible_hash",str(error)) from error

        prepared=(plan,artifact["inventory"],profile)
        resume = bool(self.frozen_discovery and self.options.get("resume_from"))
        if resume:
            from frozen_transfer_campaign import resume_source

            source,_,appended = resume_source(self.root,self.config,plan)
            shutil.copytree(source,self.out/"mobility")
            self.manifest["resume_console_appends"] = appended
            self.manifest["reused_attempts"] = len(document(source/"checkpoint.json")["attempts"])
            write_manifest(self.path,self.manifest)
        with carla_slot():
            run_campaign(self.map_dir,self.out/"topology",self.out/"mobility",self.root/"carla",
                         resume=resume,prepared=prepared,end_by=self.deadline,before_trial=guard)
        checkpoint=document(self.out/"mobility/checkpoint.json")
        self.trials=checkpoint["attempts"]
        campaign=document(self.out/"mobility/campaign_summary.json")
        if not campaign["discovery_completed"] and not self.frozen_discovery:
            raise ValidationFailure("resource_limit","The discovery budget expired before all frozen discovery cases ran")
        return {"executed":len(self.trials),"discovery_completed":campaign["discovery_completed"],
                "outcomes":[t["summary"]["category"] for t in self.trials]}

    def mobility_evidence(self):
        from corridor_evidence import observations
        from suitability_evidence import single_record
        from transfer_mobility_evidence import compare_rows

        if self.frozen_reference:
            evidence=deepcopy(self.inventory)
            evidence["cases"]=[]
            evidence["observations"]={}
            profiles=[]
            trajectories=[]
            local=[]
            plan=document(self.out/"validation/test_plan.json")
            for trial in self.trials:
                if "files" not in trial:
                    continue
                paths={k:verified(self.out,ref) for k,ref in trial["files"].items()}
                case,rows=single_record(trial["files"],paths,evidence["identity"],trial["id"])
                same(case["mobility"]["vehicles"],[plan["vehicle"]],
                     "Fresh single-vehicle configuration differed from its frozen start, model or seed")
                if trial["status"]=="technical_error":
                    case.update(outcome="technical_error",technical_cause=trial["supervision"]["stop"])
                profiles.append(case)
                trajectories.append(rows)
                local.append(reference_observations(trial,paths,rows,plan))
            repeated=None
            if len(profiles)==2:
                repeated=compare_rows(*trajectories)
                same(profiles[0]["mobility"]["vehicles"],profiles[1]["mobility"]["vehicles"],
                     "Repeated mobility used different vehicle, spawn or seed")
                status="frame_exact" if repeated["identical"] else "repeat_differs"
                for case in profiles:
                    case["reproducibility"]=status
            evidence["cases"]=profiles
            self.inventory=evidence
            result=dict(identity=evidence["identity"],attempts=self.trials,
                        cases=profiles,repeat_comparison=repeated,
                        local_evidence=local,
                        inherited_exclusions="frozen_reference_policy_only",
                        newly_inferred_exclusions=[])
        else:
            folder=self.out/"mobility"
            checkpoint=document(folder/"checkpoint.json")
            identity=checkpoint["profile"]["identity"]
            same(identity,self.analysis["identity"],"Mobility checkpoint belongs to a different map")
            result=dict(identity=identity,profile_sha256=checkpoint["profile_sha256"],
                        excluded_edges=checkpoint["excluded_edges"],
                        attempts=self.trials,local_evidence=[])
            cases=[]
            for trial in self.trials:
                loc=folder/trial["id"]
                if trial.get("frames"):
                    rows=read_rows(verified(folder,trial["frames"]))[0]
                    result["local_evidence"].append(observations(rows,trial,checkpoint["edges"]))
                    if self.frozen_discovery and trial["summary"]["category"]=="technical_error":
                        continue
                    files={k:file_identity(loc/filename,self.out) for k,filename in
                           (("frames","frames.jsonl"),("report","summary.json"),("configuration","configuration.json"))}
                    cases.append(dict(id=trial["id"],format="single",files=files))
            self.fresh_cases=cases
            if self.frozen_discovery:
                from transfer_mobility_evidence import campaign_decision

                campaign = document(folder/"campaign_summary.json")
                plan = document(self.out/"topology/test_plan.json")
                self.campaign_decision = campaign_decision(self.trials,plan,campaign["discovery_completed"])
                def observed(trial):
                    return {edge["id"] for edge in trial["summary"]["observed_transitions"]}

                traversed = {edge for trial in self.trials for edge in observed(trial)}
                passed = {edge for trial in self.trials if trial["summary"]["category"]=="success"
                          for edge in observed(trial)}
                by_id = {trial["id"]:trial for trial in self.trials}
                repeated = {edge for repeat in self.campaign_decision["repeat_assessments"] if repeat["passed_success"]
                            for edge in observed(by_id[repeat["original"]])&observed(by_id[repeat["repeat"]])}
                result.update(decision=self.campaign_decision,coverage=campaign["coverage"],
                    frozen_plan=self.manifest["inputs"]["frozen_plan"],
                    coverage_in_allowed_graph=dict(observed=len(traversed&set(plan["allowed_edge_ids"])),
                                                   total=len(plan["allowed_edge_ids"])),
                    transition_evidence={key:dict(static=edge["geometry_status"],
                        mobility=edge["mobility_status"],observed=key in traversed,
                        successful_campaign_trial=key in passed,reproduced_success=key in repeated)
                        for key,edge in checkpoint["edges"].items()},
                    ambiguously_attributed_trials=[trial["id"] for trial in self.trials
                        if trial["summary"]["attribution"]["decision"]=="inconclusive"])
        support={}
        for trial in result["local_evidence"]:
            for edge in {e for segment in trial["positive"] for e in segment["directed_edges"]}:
                support.setdefault(edge,[]).append(trial["trial"])
        result["positive_transition_trials"]=support
        result["repeated_positive_transitions"]=sorted(k for k,v in support.items() if len(v)>1)
        write_manifest(self.out/"validation/mobility_evidence.json",result)
        return {"executed":len(self.trials),"scientific_scope":"one vehicle and the measured trials"}

    def assess(self):
        if not self.catalog:
            catalog=make_fresh_catalog(self.out,self.manifest["map_identity"],self.source)
            catalog.update(paths_relative_to_catalog=True,cases=getattr(self,"fresh_cases",[]))
            write_manifest(self.out/"evidence_catalog.json",catalog)
            self.inventory=build_inventory(self.out,catalog)
        else:
            catalog=self.catalog
            if self.profile=="bounded_mobility":
                if not self.frozen_reference:
                    self.inventory["cases"]=[add_case(self.out,case,self.inventory["identity"],
                                             self.inventory["coordinates"],{}) for case in getattr(self,"fresh_cases",[])]
                    self.inventory["observations"]={}
                if self.frozen_discovery:
                    for repeat in self.campaign_decision["repeat_assessments"]:
                        for case in self.inventory["cases"]:
                            if case["mobility"]["configuration_id"] in (repeat["original"],repeat["repeat"]):
                                case["reproducibility"]="within_tolerance" if repeat["within_tolerance"] else "repeat_differs"
                self.inventory["observations"]["fresh_mobility"]=dict(
                    outcomes={state:sum(t.get("status",t.get("summary",{}).get("category"))==state for t in self.trials)
                              for state in {t.get("status",t.get("summary",{}).get("category")) for t in self.trials}},
                    falls=[t["id"] for t in self.trials if t.get("summary",{}).get("fall")],
                    excluded_edges=(document(self.out/"mobility/checkpoint.json")["excluded_edges"]
                                    if self.frozen_discovery else []),technical_errors=[t["id"] for t in self.trials
                    if t.get("status",t.get("summary",{}).get("category"))=="technical_error"])
        if self.catalog and self.profile=="evidence_reassessment":
            requests=make_requests(catalog,self.inventory)
        else:
            base=dict(osm_input=str(self.source),identity=self.inventory["identity"])
            requests=[scenario_config(mode="simulate",**base,vehicle_count=case["vehicle_count"],
                       mobility=case["mobility"]) for case in self.inventory["cases"]]
        normalized=deepcopy(self.config)
        normalized["map"]["identity"]=self.inventory["identity"]
        if self.catalog and self.profile=="bounded_mobility" and normalized.get("mobility") is None:
            matches = [c for c in self.inventory["cases"] if c["vehicle_count"]==normalized["vehicle_count"]]
            match = next(iter(matches),None)
            if self.frozen_discovery:
                match = next((c for status in ("mobility_validated","experimentally_limited","criteria_not_met")
                              for c in matches if c["outcome"]==status),match)
            if match:
                normalized["mobility"]=match["mobility"]
        if not any(r["vehicle_count"]==normalized["vehicle_count"] and
                   r.get("mobility")==normalized.get("mobility") for r in requests):
            requests.append(normalized)
        decision=assess(normalized,self.inventory)
        if self.profile=="bounded_mobility":
            # Expose an exact single-trial candidate alongside the fleet-count request.
            # The configuration and the recording remain individually identifiable.
            decision["fresh_trial_candidates"]=[
                dict(case=c["mobility"]["configuration_id"],outcome=c["outcome"])
                for c in self.inventory["cases"] if c["vehicle_count"]==normalized["vehicle_count"]]
        coordinates=self.inventory["coordinates"]["status"]
        antennas=self.inventory["coordinates"].get("measured_vehicle")
        self.report_data=dict(schema_version=1,profile=self.profile,evidence=self.inventory,
                              requested=decision,requests=requests,assessments=[assess(c,self.inventory) for c in requests],
                              coordinates=coordinates,antennas="validated_measurement" if antennas else "not_validated",
                              budget=self.budget,executed_trials=len(self.trials),
                              fresh_v2x_admission=False)
        self.manifest["suitability"]=dict(static=decision["static"],mobility=decision["mobility"],
              v2x=decision["v2x"],coordinates=coordinates,antennas=self.report_data["antennas"],
              missing=decision["missing"],not_met=decision["not_met"],
              fresh_reference_candidates=decision.get("fresh_trial_candidates",[]))
        if self.frozen_discovery:
            self.report_data["campaign_decision"] = self.campaign_decision
            self.manifest["suitability"]["campaign"] = self.campaign_decision
        write_manifest(self.out/"validation/suitability.json",self.report_data)
        return self.manifest["suitability"]

    def report(self):
        data=self.report_data
        body=human_report(data)
        campaign = data.get("campaign_decision")
        if campaign is not None:
            body += "\n## Eingefrorene Kampagne\n\n"+"\n".join(
                f"- {label} `{campaign[key]}`" for key,label in
                (("single_vehicle","Einzelfahrzeugeignung"),("reproducible_single_vehicle","Wiederholbarkeit"),
                 ("two_vehicle_preparation","Vorbereitung eines Zwei-Fahrzeug-Piloten"),
                 ("two_vehicle","Mehrfahrzeugeignung"),("dynamic_v2x","Dynamische V2X-Eignung")))+"\n"
        (self.out/"validation/suitability.md").write_text(
            body+f"\n## Dieser Lauf\n\nProfil `{self.profile}`. "
            f"{len(self.trials)} physisch gestartete Versuche. "
            f"Koordinatenstatus `{data['coordinates']}`, Antennenstatus `{data['antennas']}`.\n",
            encoding="utf-8")
        return {"executed_trials":len(self.trials),"fresh_v2x_admission":False}

    def fresh_phases(self):
        self.phase("archive",self.archive,paths=("map/map.osm","validation/archive_map.json"))
        self.phase("convert",self.convert,paths=("map/map.xodr","map/map_with_shoulders.xodr","map/sumo.net.xml",
                                                "validation/convert_map.json","logs/convert.log","logs/convert.jsonl"),
                   trace="logs/convert.jsonl")
        self.phase("scene",self.scene,paths=("map/sionna_scene","validation/scene_map.json",
                                            "validation/scene_load.json","logs/scene.log","logs/scene.jsonl",
                                            "logs/scene_readiness.log","logs/scene_readiness.jsonl"),
                   trace="logs/scene.jsonl")
        self.fresh_checks()

    def fresh_checks(self):
        self.phase("map_manifest",self.map_manifest,paths=("validation/map_identity.json",))
        self.phase("carla_init",self.static_world,paths=("map/map_manifest.json","map/static_world.json",
                   "logs/carla_static_server.log","logs/carla_static_worker.log","map/static_resources.jsonl"),
                   trace="map/static_resources.jsonl")
        self.phase("topology",self.topology,paths=("topology/analysis.json","topology/polylines.json"))
        self.phase("geometry_risk",self.geometry_risk,paths=("validation/geometric_risks.json",))
        self.phase("static_mesh",self.mesh)
        self.phase("coordinate_preparation",self.coordinates,paths=("coordinates",
                   "logs/coordinate_preparation.log","logs/coordinate_preparation.jsonl"),
                   trace="logs/coordinate_preparation.jsonl")

    def phases(self):
        self.manifest.update(execution_scope="validation_preflight" if self.inputs_only else self.profile,
                             validation_profile=self.profile,validation_budget=self.budget,attempted_trials=0,
                             limitations=LIMITATIONS)
        self.phase("input",self.input,paths=("validation/osm_integrity.json",))
        fresh=("archive","convert","scene","map_manifest","carla_init","topology","geometry_risk",
               "static_mesh","coordinate_preparation")
        if self.inputs_only:
            for name in (*fresh,"test_plan","mobility_tests","mobility_evidence","eligibility","report"):
                self.phase(name,skip="inputs_only")
            return
        if self.catalog:
            for name in fresh:
                if name=="map_manifest":
                    self.phase(name,self.archived,paths=("validation/inventory.json",))
                else:
                    self.phase(name,skip="reused_hash_bound_artifacts")
        else:
            self.fresh_phases()
        reason=None
        if self.profile!="bounded_mobility":
            reason="profile_uses_no_physical_trials"
            if self.profile=="static" and not self.catalog:
                self.phase("test_plan",lambda:self.plan(preview=True),
                           paths=("topology/test_plan.json","validation/test_plan.json"))
            else:
                self.phase("test_plan",skip=reason)
        else:
            self.plan_reason=None
            self.phase("test_plan",self.plan,paths=("topology/test_plan.json","validation/test_plan.json"))
            reason=self.plan_reason
        if reason:
            self.phase("mobility_tests",skip=reason)
            self.phase("mobility_evidence",skip=reason)
        else:
            def mobility():
                result=self.run_mobility()
                self.manifest["attempted_trials"]=result["executed"]
                result["trial_resources"]={
                    t["id"]:resource_summary(self.out/"mobility"/t["id"]/"resources.jsonl") for t in self.trials}
                return result
            self.phase("mobility_tests",mobility,paths=("mobility",))
            self.phase("mobility_evidence",self.mobility_evidence,paths=("validation/mobility_evidence.json",))
        self.phase("eligibility",self.assess,paths=("validation/suitability.json","evidence_catalog.json"))
        self.phase("report",self.report,paths=("validation/suitability.md",))

    def run(self):
        try:
            self.phases()
        except (PhaseFailure,ValidationFailure,OSError,ValueError,TypeError,KeyError,RuntimeError,IndexError,
                subprocess.SubprocessError,KeyboardInterrupt) as error:
            name=self.current
            defaults={"input":"incompatible_hash","map_manifest":"incompatible_hash","convert":"conversion_failed",
                      "scene":"scene_generation_failed","archive":"conversion_failed","carla_init":"carla_initialization_failed",
                      "test_plan":"validation_budget_exceeded"}
            code=getattr(error,"code","missing_artifact" if isinstance(error,FileNotFoundError) else
                         defaults.get(name,"validation_runtime_error"))
            progress=self.out/"mobility/progress.json"
            if progress.is_file():
                self.manifest["attempted_trials"]=len(document(progress)["attempts"])
            checkpoint=self.out/"mobility/checkpoint.json"
            if checkpoint.is_file():
                self.manifest["attempted_trials"]=len(document(checkpoint)["attempts"])
            (self.out/"validation/failure.md").write_text(
                f"# Validierung unterbrochen\n\nPhase `{name}` · `{code}`\n\n{error}\n",encoding="utf-8")
            record_phase(self.path,self.manifest,name,"failed",
                         artifacts=self.files("validation/failure.md","map","topology","logs","mobility"),
                         error_code=code,detail=str(error))
            print(f"{name}: {error}",file=sys.stderr)
            return 3 if self.manifest["outcome"]=="technical_failure" else 2
        if self.trials and all(t.get("status",t.get("summary",{}).get("category"))=="technical_error"
                               for t in self.trials):
            self.manifest["outcome"]="technical_failure"
            write_manifest(self.path,self.manifest)
            return 3
        return 0
