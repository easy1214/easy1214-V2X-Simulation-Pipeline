"""Admit an already reviewed discovery campaign through its immutable inputs."""

import hashlib
import math
from copy import deepcopy
from datetime import datetime
from itertools import combinations

from experimental_map_validation import edge_id
from freeze_transfer_plan import verify
from map_manifest import file_identity
from pipeline_contract import PhaseFailure, digest_ok
from suitability_evidence import document, same, verified
from transfer_mobility_evidence import repeat_choices


OPTION_KEYS = {"profile", "local_osm_only", "shoulders", "recovery", "seed", "step_s",
               "minimum_distance_m", "source_sha256", "catalog", "frozen_plan", "resume_from"}


def check_options(config):
    options = config["validation"]
    sealed = options["frozen_plan"]
    if (options["profile"]!="bounded_mobility" or not options.get("catalog")
            or config["vehicle_count"]!=1 or config.get("mobility") is not None
            or config.get("radio") is not None or options.get("shoulders",False)
            or set(options)-OPTION_KEYS or not isinstance(sealed,dict) or set(sealed)!={"binding","plan"}):
        raise PhaseFailure("invalid_configuration","Frozen discovery requires the pinned catalog and a single vehicle without overrides")
    references = [*sealed.values()]
    if "resume_from" in options:
        references.append(options["resume_from"])
    for ref in references:
        if not isinstance(ref,dict) or set(ref)!={"path","sha256"} or not ref["path"] or not digest_ok(ref["sha256"]):
            raise PhaseFailure("invalid_configuration","Provide path and SHA-256 for both frozen discovery references")


def check_cases(plan, inventory):
    cases = plan["discovery"]
    allowed = set(plan["allowed_edge_ids"])
    edges = inventory["edges"]
    candidates = inventory["assessment"]["candidates"]
    if (not 4<=len(cases)<=6 or plan["max_runs"]!=len(cases)+2
            or plan["repeat_rules"]["problem_max"]!=1 or plan["repeat_rules"]["success_max"]!=1):
        raise PhaseFailure("validation_budget_exceeded","Frozen campaign exceeds the independent or conditional repeat budget")
    if any(len({case[k] for case in cases})!=len(cases) for k in ("id","seed","start_lane","target_edge")):
        raise ValueError("Frozen discovery cases must have distinct IDs, seeds, starts and targets")
    if (not allowed or len(allowed)!=len(plan["allowed_edge_ids"]) or not allowed<=edges.keys()
            or plan["initial_evidence"]!={"positive_edges":[],"excluded":[]} or plan["executed"] is not False):
        raise ValueError("Frozen route graph is incompatible with the empty-evidence analysis")
    for index,case in enumerate(cases,1):
        prefix, witness = case["path"],case["witness"]
        start = candidates[case["start_lane"]]
        if (case["id"]!=f"D{index:02}" or type(case["seed"]) is not int or not 1<=case["seed"]<2**31
                or not start["eligible"] or case["position_m"]!=start["position_m"] or case["spawn"]!=start["spawn"]
                or len(prefix)<2 or prefix[0]!=case["start_lane"] or prefix!=witness[:len(prefix)]
                or case["target_edge"]!=edge_id(*prefix[-2:])
                or case["nominal_m"]<500 or len(set(witness))!=len(witness)
                or any(edge_id(a,b) not in allowed for a,b in zip(witness,witness[1:]))):
            raise ValueError(f"Invalid frozen start, seed, target or continuation for {case['id']}")
    if any(math.dist(a["position_m"][:2],b["position_m"][:2])<60 for a,b in combinations(cases,2)):
        raise ValueError("Frozen starts violate the 60 m separation")


def check_protocol(config, plan):
    options, resources = config["validation"],config["resources"]
    limits = config["validation_budget"]
    if limits!={"max_trials":plan["max_runs"],"max_repeats":2,"trial_seconds":plan["seconds"]}:
        raise PhaseFailure("validation_budget_exceeded","Requested trial budget differs from the frozen campaign")
    settings = {"seed":"planner_seed","step_s":"step_s","minimum_distance_m":"minimum_distance_m"}
    watchdogs = {"startup_timeout_s":"ready_timeout_s","frame_timeout_s":"frame_timeout_s",
                "minimum_available_ram_gib":"minimum_host_available_gib","max_owned_rss_gib":"maximum_owned_rss_gib",
                "wall_limit_s":"batch_wall_s"}
    if (any(options.get(k)!=plan[v] for k,v in settings.items())
            or any(resources[k]!=plan[v] for k,v in watchdogs.items())
            or resources["max_carla_servers"]!=1):
        raise ValueError("Scenario would change the frozen mobility or resource parameters")
    expected = dict(vehicle="vehicle.tesla.model3",seconds=60,step_s=.05,speed_kmh=30,
                    minimum_distance_m=300,expected_frames=1200,recovery=False,weather="ClearNoon",
                    traffic_lights="unmodified",one_tick_client=True,carla_single_server=True)
    if any(plan[k]!=v for k,v in expected.items()):
        raise ValueError("The runner does not implement these frozen vehicle or mobility parameters")


def admit(root, config):
    check_options(config)
    options = config["validation"]
    references = options["frozen_plan"]
    binding_path = verified(root,references["binding"])
    path = verified(root,references["plan"])
    same(verify(binding_path),path,"Approved binding refers to a different plan")
    binding = document(binding_path)
    identity = {key.removesuffix("_sha256"):digest for key,digest in binding["identity"].items()}
    same(identity,config["map"]["identity"],"Frozen discovery refers to another map")
    source = (root/config["map"]["osm_input"]).resolve()
    same(file_identity(source)["sha256"],identity["osm"],"Original OSM differs from the archived map")
    same(verified(root,options["catalog"]),verified(root,binding["references"]["catalog"]),
         "Scenario uses a different static evidence catalog")
    plan = document(path)
    graph = verified(root,binding["references"]["graph"])
    check_protocol(config,plan)
    check_cases(plan,document(graph)["inventory"])
    return path, graph, binding_path


def check_attempt(plan, case, repeated, attempts):
    if len(attempts)>=plan["max_runs"]:
        raise PhaseFailure("validation_budget_exceeded","Frozen physical budget exhausted")
    originals = [attempt for attempt in attempts if not attempt["repeat_of"]]
    if repeated is None:
        if len(originals)>=len(plan["discovery"]) or case!=plan["discovery"][len(originals)]:
            raise ValueError("Unexpected attempt, start or seed in the frozen discovery order")
        return
    completed = {attempt["repeat_of"] for attempt in attempts if attempt["repeat_of"]}
    permitted = [attempt for attempt in repeat_choices(originals,plan) if attempt["id"] not in completed]
    if (len(originals)!=len(plan["discovery"]) or not permitted
            or repeated!=permitted[0]["id"] or case!=permitted[0]["case"]):
        raise ValueError("Attempt does not match the next conditional repeat")


def resume_source(root,config,plan):
    """Verify a stopped campaign before importing its already executed cases."""
    source = verified(root,config["validation"]["resume_from"])
    previous = document(source)
    current = deepcopy(config)
    current["validation"].pop("resume_from")
    prior = deepcopy(previous["configuration"])
    prior["validation"].pop("resume_from",None)
    same(prior,current,"Resume would change the previous campaign configuration")
    phase = previous["phases"]["mobility_tests"]
    if (previous["status"]!="stopped" or phase["status"]!="failed"
            or not phase["error"]["detail"].startswith("CARLA or Traffic Manager port is in use:")):
        raise ValueError("Continuation requires a stop on port availability before a new trial starts")
    evidence = {key:ref for key,ref in phase["artifacts"].items() if key.startswith("mobility/")}
    mobility = source.parent/"mobility"
    if set(evidence)!={str(p.relative_to(source.parent)) for p in mobility.rglob("*") if p.is_file()}:
        raise ValueError("The stopped run has unregistered mobility files")
    appended_logs = {}
    for key,ref in evidence.items():
        path = source.parent/key
        current = file_identity(path,source.parent)
        if current==ref:
            continue
        # CARLA may flush its own diagnostic stdout during shutdown. Only accept a
        # proven append to that log. The checkpoint, frames and all other files stay exact.
        if path.name=="server.log":
            digest = hashlib.sha256()
            for prefix_size,byte in enumerate(path.read_bytes()):
                if digest.hexdigest()==ref["sha256"]:
                    appended_logs[key] = dict(pinned_prefix_bytes=prefix_size,before=ref,after=current)
                    break
                digest.update(bytes((byte,)))
        if key not in appended_logs:
            raise ValueError(f"Previous campaign artifact changed: {key}")
    checkpoint = document(mobility/"checkpoint.json")
    attempts = checkpoint["attempts"]
    same(previous["attempted_trials"],len(attempts),"Checkpoint does not account for every previous attempt")
    for index,a in enumerate(attempts):
        check_attempt(plan,a["case"],a["repeat_of"],attempts[:index])
    completed = {a["id"] for a in attempts}
    pending = [p for p in mobility.iterdir() if p.is_dir() and p.name not in completed]
    if len(pending)>1 or any({p.name for p in folder.iterdir()}!={"configuration.json"} for folder in pending):
        raise ValueError("A pending directory has evidence of a physical start")
    elapsed = (datetime.fromisoformat(previous["finished_at"])-datetime.fromisoformat(previous["started_at"])).total_seconds()
    return mobility,elapsed+previous.get("prior_campaign_wall_s",0.),appended_logs
