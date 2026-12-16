"""Versioned configuration, phase outcomes and run provenance for the future pipeline."""

from copy import deepcopy
from datetime import datetime, timezone
import math
from uuid import uuid4

from experimental_map_validation import profile_key
from map_manifest import write_manifest

VERSION = 1
MODES = {
    "validate": ("input", "archive", "convert", "scene", "map_manifest", "carla_init", "topology",
                 "geometry_risk", "static_mesh", "coordinate_preparation", "test_plan",
                 "mobility_tests", "mobility_evidence", "eligibility", "report"),
    "simulate": ("eligibility", "carla_init", "map_load", "mobility", "recording", "pose_validation",
                 "coordinate_validation", "antenna_geometry", "rsu", "channels", "statistics",
                 "visualization", "video", "radio_map"),
    "replay": ("eligibility", "recording", "pose_validation", "coordinate_validation",
               "antenna_geometry", "rsu", "channels", "statistics", "visualization", "video", "radio_map"),
}
ERRORS = {
    "invalid_osm":"criteria_not_met", "conversion_failed":"technical_error",
    "carla_startup_timeout":"technical_error", "missing_artifact":"missing_evidence",
    "incompatible_hash":"incompatible_evidence", "insufficient_mobility":"missing_evidence",
    "mobility_criteria_failed":"criteria_not_met", "frame_stall":"technical_error",
    "invalid_poses":"criteria_not_met", "coordinate_validation_failed":"criteria_not_met",
    "missing_road_mesh":"criteria_not_met", "rsu_unsuitable":"criteria_not_met",
    "solver_failed":"technical_error", "resource_limit":"technical_error",
    "invalid_configuration":"criteria_not_met", "unsupported_mode":"criteria_not_met",
    "profile_not_admitted":"criteria_not_met", "optional_output_failed":"technical_error",
    "optional_output_unavailable":"missing_evidence", "reference_regression":"criteria_not_met",
    "software_unavailable":"technical_error", "upstream_technical_error":"technical_error",
    "scene_generation_failed":"technical_error", "carla_initialization_failed":"technical_error",
    "no_eligible_start":"criteria_not_met", "insufficient_reachability":"criteria_not_met",
    "validation_budget_exceeded":"criteria_not_met", "validation_runtime_error":"technical_error",
    "actor_creation_failed":"technical_error", "mobility_execution_failed":"technical_error",
}
DEFAULTS = {
    "schema_version": VERSION,
    "validation_budget": {"max_trials": 12, "max_repeats": 4, "trial_seconds": 60},
    "outputs": {"visualization": {"enabled": False, "thresholds_db": [85,100]},
                "video": {"enabled": False, "resolution": [1920,1080], "fps": 20},
                "radio_map": {"enabled": False, "cell_m": 5., "receiver_height_m": 1.7}},
    "resources": {"startup_timeout_s": 175, "frame_timeout_s": 14, "wall_limit_s": 1200,
                  "minimum_available_ram_gib": 8, "max_owned_rss_gib": 12, "max_carla_servers": 1},
}
MAP_KEYS = {"osm","xodr","scene"}


class PhaseFailure(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def digest_ok(value):
    return isinstance(value,str) and len(value)==64 and all(c in "0123456789abcdef" for c in value)


def positive(value):
    return type(value) in {int,float} and math.isfinite(value) and value>0


def scenario_config(*, mode, osm_input, identity, vehicle_count, mobility=None, radio=None):
    value=deepcopy(DEFAULTS)
    value.update(mode=mode,map=dict(osm_input=osm_input,identity=identity),vehicle_count=vehicle_count,
                 mobility=mobility,radio=radio)
    validate_config(value)
    return value


def validate_config(value):
    if (value.get("schema_version")!=VERSION or value.get("mode") not in MODES
            or type(value.get("vehicle_count")) is not int or value["vehicle_count"]<1):
        raise ValueError("Invalid scenario schema, mode or vehicle count")
    source=value["map"]
    identity=source["identity"]
    if not isinstance(source["osm_input"],str) or not source["osm_input"]:
        raise ValueError("Expected an OSM source path")
    if identity is None:
        if value["mode"]!="validate":
            raise ValueError("Only validate may start without a map identity")
    elif set(identity)!=MAP_KEYS or not all(map(digest_ok,identity.values())):
        raise ValueError("Expected pinned OSM, OpenDRIVE and scene hashes")
    resources=value["resources"]
    if set(resources)!=set(DEFAULTS["resources"]) or resources["max_carla_servers"]!=1 or not all(
        positive(v) for v in resources.values()):
        raise ValueError("Invalid resource limits")
    budget=value["validation_budget"]
    if (set(budget)!=set(DEFAULTS["validation_budget"]) or not all(type(v) is int and v>=0 for v in budget.values())
            or not budget["trial_seconds"] or budget["max_repeats"]>budget["max_trials"]):
        raise ValueError("Invalid validation budget")
    outputs=value["outputs"]
    if set(outputs)!=set(DEFAULTS["outputs"]) or any(type(v["enabled"]) is not bool for v in outputs.values()):
        raise ValueError("Invalid output configuration")
    low,high=outputs["visualization"]["thresholds_db"]
    width,height=outputs["video"]["resolution"]
    if (not positive(low) or not positive(high) or low>=high or not all(
            positive(v) for v in (width,height,outputs["video"]["fps"],outputs["radio_map"]["cell_m"],
                                  outputs["radio_map"]["receiver_height_m"]))):
        raise ValueError("Invalid visualization, video or radio map settings")
    m=value.get("mobility")
    if m is None:
        if value["mode"]!="validate" or value.get("radio") is not None:
            raise ValueError("A concrete mobility configuration is required")
        return
    cars=m["vehicles"]
    if (len(cars)!=value["vehicle_count"] or len({v["id"] for v in cars})!=len(cars)
            or not all(digest_ok(m[k]) for k in ("profile_sha256","navigation_sha256"))
            or not positive(m["seconds"]) or not positive(m["rate_hz"]) or not m["navigation_mode"]
            or not m.get("configuration_id") or type(m["tm_seed"]) is not int
            or (value["mode"]=="replay" and not digest_ok(m.get("recording_sha256")))):
        raise ValueError("Invalid mobility configuration or recording identity")
    for car in cars:
        if (not car["id"] or not car["model"] or type(car["seed"]) is not int or len(car["start"])!=3
                or any(type(x) not in {int,float} or not math.isfinite(x) for x in car["start"])):
            raise ValueError("Invalid vehicle, seed or start station")
    radio=value.get("radio")
    if radio is None:
        return
    if (radio["kind"] not in {"v2i","v2v"} or not positive(radio["frequency_hz"])
            or not positive(radio["rate_hz"]) or radio["fspl_model"]!="free_space_3d"
            or radio["rate_hz"]>m["rate_hz"] or not (m["rate_hz"]/radio["rate_hz"]).is_integer()
            or not radio["solver"] or not radio["antenna"]):
        raise ValueError("Invalid radio scenario or sampling grid")
    vehicles={car["id"] for car in cars}
    if set(radio["vehicle_antennas_m"])!=vehicles or any(
        len(vec)!=3 or not all(math.isfinite(x) for x in vec) for vec in radio["vehicle_antennas_m"].values()):
        raise ValueError("Expected one finite local antenna per vehicle")
    endpoints=set(vehicles)
    rsu=radio.get("rsu")
    if radio["kind"]=="v2i":
        if (not rsu or not rsu["id"] or rsu["id"] in endpoints or not positive(rsu["height_m"])
                or not rsu["strategy"] or (value["mode"]=="replay" and not digest_ok(rsu.get("artifact_sha256")))):
            raise ValueError("V2I requires a bound station placement or a simulation placement strategy")
        endpoints.add(rsu["id"])
    elif rsu is not None:
        raise ValueError("V2V has no stationary unit")
    links=radio["links"]
    if not links or len({tuple(link) for link in links})!=len(links) or any(
            len(link)!=2 or link[0]==link[1] or set(link)-endpoints
            or (rsu is not None and rsu["id"] not in link) for link in links):
        raise ValueError("Invalid directed links")


def mobility_signature(mobility):
    """The recording hash is checked separately from a fresh-run configuration."""
    return profile_key({k:v for k,v in mobility.items() if k not in {"recording_sha256","configuration_id"}})


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def new_manifest(config, versions, *, inputs=None):
    validate_config(config)
    return dict(schema_version=VERSION,run_id=str(uuid4()),mode=config["mode"],configuration=deepcopy(config),
                configuration_sha256=profile_key(config),software_versions=versions,
                map_identity=config["map"]["identity"],started_at=utc_now(),finished_at=None,
                inputs=deepcopy(inputs or {}),outputs={},status="running",outcome=None,limitations=[],
                phases={key:dict(status="pending") for key in MODES[config["mode"]]})


def record_phase(path, manifest, name, status, *, artifacts=None, measurements=None, validation=None,
                 error_code=None, detail=None, optional=False):
    """Atomically persist one phase. Terminal failure blocks remaining phases."""
    phases=manifest["phases"]
    if manifest["status"]!="running" or name not in phases:
        raise ValueError("Phase cannot change in this run")
    phase=phases[name]
    if phase["status"] not in {"pending","running"}:
        raise ValueError("Phase has already reached its terminal state")
    for key, previous in phases.items():
        if key==name:
            break
        if previous["status"] not in {"passed","skipped","optional_failed"}:
            raise ValueError("An upstream phase is incomplete")
    if status=="failed":
        outcome=ERRORS.get(error_code)
        if outcome is None:
            raise ValueError("Unknown phase error")
        phase["error"]=dict(code=error_code,kind=outcome,detail=detail)
        if optional and name in {"visualization","video","radio_map"}:
            status="optional_failed"
        else:
            manifest["status"]="stopped"
            manifest["outcome"]="technical_failure" if outcome=="technical_error" else "rejected"
            for later in phases.values():
                if later is not phase and later["status"]=="pending":
                    later.update(status="blocked",blocked_by=name)
    elif status not in {"running","passed","skipped"} or error_code:
        raise ValueError("Invalid phase status")
    phase.setdefault("started_at",utc_now())
    phase["status"]=status
    phase.setdefault("artifacts",{}).update(artifacts or {})
    phase.setdefault("measurements",{}).update(measurements or {})
    phase.setdefault("validation",{}).update(validation or {})
    if artifacts:
        manifest["outputs"][name]=dict(phase["artifacts"])
    if status!="running":
        phase["finished_at"]=utc_now()
    if all(v["status"] in {"passed","skipped","optional_failed"} for v in phases.values()):
        manifest["status"]=("completed_with_warnings" if any(v["status"]=="optional_failed"
                            for v in phases.values()) else "completed")
        manifest["outcome"]="limited_success" if manifest["status"]=="completed_with_warnings" else "success"
    if manifest["status"]!="running":
        manifest["finished_at"]=utc_now()
    write_manifest(path,manifest)
