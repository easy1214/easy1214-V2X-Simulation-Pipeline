"""Verify static transfer evidence and freeze the proposed bounded campaign without CARLA."""

import argparse
from collections import defaultdict
from itertools import combinations
import json
import math
from pathlib import Path
import random
import subprocess

from analyze_transfer_map import bind, check_binding, plan_cases
from corridor_evidence import route_probe
from experimental_spawn_selection import adjacency, closure
from map_manifest import file_identity, read_xml, write_manifest
from suitability_evidence import verified

MIN_CONTINUATION_M = 500.
MIN_SEPARATION_M = 60.
MIN_MESH_HIT_FRACTION = .90
MIN_STARTS = 4
MAX_STARTS = 6
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def document(path):
    return json.loads(path.read_text())


def static_inputs(run, audit_path):
    manifest_path = run/"run_manifest.json"
    manifest = document(manifest_path)
    phase_files = {
        "carla_init": "map/static_world.json",
        "topology": "topology/analysis.json",
        "geometry_risk": "validation/geometric_risks.json",
        "eligibility": "validation/suitability.json",
    }
    if (manifest["status"]!="completed" or manifest["validation_profile"]!="static"
            or manifest["attempted_trials"]!=0 or manifest["phases"]["static_mesh"]["status"]!="passed"
            or manifest["configuration"]["validation"].get("shoulders",False)):
        raise ValueError("A completed static validation of the base road geometry is required")
    for phase,path in phase_files.items():
        entry = manifest["phases"][phase]
        if entry["status"]!="passed" or file_identity(run/path,run)!=entry["artifacts"].get(path):
            raise ValueError(f"Static phase artifact has changed: {path}")
    for phase, path in (("topology","topology/polylines.json"),("carla_init","map/map_manifest.json"),
                        ("eligibility","evidence_catalog.json"),("convert","map/sumo.net.xml")):
        if file_identity(run/path,run)!=manifest["phases"][phase]["artifacts"].get(path):
            raise ValueError(f"Static phase artifact has changed: {path}")
    identity = bind(run/"map")
    if manifest["map_identity"]!={key.removesuffix("_sha256"):value for key,value in identity.items()}:
        raise ValueError("The manifest identity differs from the archived map or scene")
    analysis = document(run/"topology/analysis.json")
    check_binding(analysis,identity)
    audit = document(audit_path)
    declared = analysis["osm_inventory"]["declared"]
    if (not audit["passed"] or audit["source"]["sha256"]!=identity["osm_sha256"]
            or audit["bounds_wsen"]!=[declared[key] for key in ("minlon","minlat","maxlon","maxlat")]):
        raise ValueError("Input audit does not match the archived map and export window")
    if analysis["initial_mobility_evidence"]!={"status":"untested","excluded_edges":[],"observations":[]}:
        raise ValueError("Transfer planning starts with empty experimental evidence")
    return manifest,analysis,audit


def reassessed_status(run, manifest, reassessment):
    review = document(reassessment)
    result_name = "validation/suitability.json"
    if (review["status"]!="completed" or review["validation_profile"]!="evidence_reassessment"
            or review["attempted_trials"]!=0 or review["map_identity"]!=manifest["map_identity"]
            or review["inputs"]["evidence_catalog"]!=file_identity(run/"evidence_catalog.json")
            or review["phases"]["eligibility"]["status"]!="passed"
            or review["phases"]["eligibility"]["artifacts"].get(result_name)
            !=file_identity(reassessment.parent/result_name,reassessment.parent)):
        raise ValueError("Reassessment is not bound to the exact static run")
    return review["suitability"]["static"]


def in_window_lanes(run, lanes, candidates, bounds):
    xodr = read_xml(run/"map/map.xodr","OpenDRIVE").find("header")
    location = read_xml(run/"map/sumo.net.xml","net").find("location")
    projection = xodr.findtext("geoReference").split()
    offset = xodr.find("offset")
    dx,dy = (float(offset.get(axis)) for axis in ("x","y"))
    if (projection!=location.get("projParameter").split() or "+proj=utm" not in projection
            or float(offset.get("hdg"))!=0.
            or any(abs(local+offset)>1e-8 for local,offset in
                   zip(map(float,location.get("netOffset").split(",")),(dx,dy),strict=True))):
        raise ValueError("Expected the audited unrotated CARLA/SUMO UTM convention")
    polylines = document(run/"topology/polylines.json")
    samples = [(key,p) for key,lane in lanes.items() if all(lane["endpoint_positions_m"])
               for p in (*lane["endpoint_positions_m"],*polylines[key],
                         candidates.get(key,{}).get("position_m")) if p is not None]
    if not samples:
        raise ValueError("No lane samples are available for the export window check")
    command = ["cct","-d","12","+proj=pipeline","+step","+inv",*projection,
               "+step","+proj=unitconvert","+xy_in=rad","+xy_out=deg"]
    result = subprocess.run(command,input="".join(f"{p[0]+dx:.12f} {dy-p[1]:.12f} 0 0\n" for _,p in samples),
                            capture_output=True,text=True,timeout=15,check=True)
    west,south,east,north = bounds
    support = defaultdict(list)
    for (lane,_),line in zip(samples,result.stdout.splitlines(),strict=True):
        lon,lat = map(float,line.split()[:2])
        support[lane].append(west<=lon<=east and south<=lat<=north)
    return {lane for lane,inside in support.items() if all(inside)}


def mesh_support(world):
    rays = world["rays"]
    # Generated OpenDRIVE meshes can have no CARLA semantics. Require a road-level hit
    # and keep the observed semantic labels in the original ray record.
    hits = [ray for ray in rays if any(hit["label"].split(".")[-1].lower() in {"roads","roadlines","none","unlabeled"}
                                     and abs(hit["position"][2]-ray["point"][2])<=.25
                                     for hit in ray["hits"] or ())]
    counts = dict(samples=len(rays),plausible_hits=len(hits),api_errors=sum(ray["hits"] is None for ray in rays))
    counts["fraction"] = len(hits)/len(rays) if rays else 0.
    return {ray["lane"] for ray in hits},counts


def select_campaign(analysis, edges, hit_lanes, seed):
    inventory = analysis["inventory"]
    lanes = inventory["lanes"]
    forward,reverse = adjacency(lanes,edges)
    lengths = {key:lane["end_s"]-lane["start_s"] for key,lane in lanes.items()}
    weak = {key:(*forward[key],*reverse[key]) for key in lanes}
    supported = {lane for hit in hit_lanes for lane in closure(hit,weak)}
    ranking = {key:1.6*bool(edge["geometric_features"]) for key,edge in edges.items()}

    def qualify(case):
        prefix = case["path"]
        if prefix[0] not in supported:
            return None
        _,direction,station = case["spawn"]
        lane = lanes[prefix[0]]
        remaining = lane["end_s"]-station if direction<0 else station-lane["start_s"]
        total = remaining+sum(lengths[key] for key in prefix[1:])
        forbidden = set(prefix[:-1])
        continuation = {key:[v for v in successors if v not in forbidden] for key,successors in forward.items()}
        rng = random.Random(f"{seed}:{'/'.join(prefix)}")
        result = route_probe(prefix[-1],total,continuation,lengths,ranking,rng,MIN_CONTINUATION_M)
        if result is None:
            return None
        witness,meters = result
        return {"witness":[*prefix[:-1],*witness],"nominal_m":meters,
                "surface_evidence_lanes":sorted(closure(prefix[0],weak)&hit_lanes)}

    return plan_cases(inventory,analysis["identity"],seed=seed,limit=MAX_STARTS,
                      excluded_edges=set(inventory["edges"])-edges.keys(),qualify=qualify,
                      minimum_separation_m=MIN_SEPARATION_M)


def freeze(run, audit_path, out, *, reassessment=None):
    manifest,analysis,audit = static_inputs(run,audit_path)
    identities = analysis["identity"]
    source_paths = {"input_audit":audit_path,"static_manifest":run/"run_manifest.json",
                    "catalog":run/"evidence_catalog.json","map_manifest":run/"map/map_manifest.json",
                    "graph":run/"topology/analysis.json","polylines":run/"topology/polylines.json",
                    "risks":run/"validation/geometric_risks.json","rays":run/"map/static_world.json",
                    "eligibility":run/"validation/suitability.json","sumo_net":run/"map/sumo.net.xml"}
    static_status = manifest["suitability"]["static"]
    if reassessment is not None:
        static_status = reassessed_status(run,manifest,reassessment)
        source_paths["reassessment"] = reassessment
        source_paths["reassessed_eligibility"] = reassessment.parent/"validation/suitability.json"
    references = {key:file_identity(path) for key,path in source_paths.items()}
    world = document(source_paths["rays"])
    hit_lanes,mesh = mesh_support(world)
    inventory = analysis["inventory"]
    inside = in_window_lanes(run,inventory["lanes"],inventory["assessment"]["candidates"],audit["bounds_wsen"])
    allowed = {key:edge for key,edge in inventory["edges"].items()
               if edge["source"] in inside and edge["target"] in inside}
    hit_lanes &= inside
    scene = document(source_paths["map_manifest"])["sionna_scene"]
    assets = [ref["path"] for ref in scene["referenced_files"]]
    gates = {"static_suitability":static_status=="statically_suitable",
             "identical_live_offline_graph":not (world["live_only"] or world["offline_only"]),
             "road_and_building_meshes":any("_roads_" in name for name in assets)
             and any("buildings-" in name for name in assets),
             "mesh_samples":mesh["fraction"]>=MIN_MESH_HIT_FRACTION and mesh["api_errors"]==0}
    seed = manifest["configuration"]["validation"]["seed"]
    plan = None
    if all(gates.values()):
        try:
            plan = select_campaign(analysis,allowed,hit_lanes,seed)
        except ValueError as error:
            if str(error)!="No plausible test route under the declared graph bounds":
                raise
    cases = plan["discovery"] if plan else []
    gates["four_to_six_supported_starts"] = MIN_STARTS<=len(cases)<=MAX_STARTS
    gates["straight_control_and_curve_or_junction"] = (
        any("straight_control" in case["tags"] for case in cases)
        and any({"curved_or_mixed","junction"}.intersection(case["tags"]) for case in cases))
    passed = all(gates.values())
    out.mkdir()
    if plan:
        plan.update(max_runs=len(cases)+2,ready_timeout_s=175,per_case_wall_s=270,batch_wall_s=2700,
                    frame_timeout_s=14,planner_seed=seed,analysis_sha256=references["graph"]["sha256"],
                    allowed_edge_ids=sorted(allowed),initial_evidence={"positive_edges":[],"excluded":[]})
        plan["repeat_rules"].update(problem_max=1,success_max=1,
            selection="first attributable nontechnical mobility failure, then first strict success; same start and seed")
        write_manifest(out/"test_plan.json",plan)
    result = dict(schema_version=1,identity=identities,status="ready_for_review" if passed else "criteria_not_met",
                  passed=passed,executed_trials=0,gates=gates,references=references,mesh=mesh,
                  in_window_sections=len(inside),in_window_edges=len(allowed),planned_starts=len(cases),
                  minimum_start_separation_m=min((math.dist(a["position_m"][:2],b["position_m"][:2])
                                                 for a,b in combinations(cases,2)),default=None),
                  proposed_plan=file_identity(out/"test_plan.json") if plan else None)
    write_manifest(out/"binding.json",result)
    return result


def verify(binding_path):
    binding = document(binding_path)
    references = {key:verified(PROJECT_ROOT,ref) for key,ref in binding["references"].items()}
    run = references["static_manifest"].parent
    manifest,analysis,_ = static_inputs(run,references["input_audit"])
    static_status = (reassessed_status(run,manifest,references["reassessment"]) if "reassessment" in references
                     else manifest["suitability"]["static"])
    if (binding["schema_version"]!=1 or not binding["passed"] or binding["executed_trials"]!=0
            or binding["identity"]!=analysis["identity"] or not all(binding["gates"].values())
            or static_status!="statically_suitable"):
        raise ValueError("The static review has not passed")
    plan = verified(PROJECT_ROOT,binding["proposed_plan"])
    campaign = document(plan)
    check_binding(campaign,analysis["identity"])
    if (campaign["analysis_sha256"]!=binding["references"]["graph"]["sha256"]
            or campaign["planner_seed"]!=manifest["configuration"]["validation"]["seed"]):
        raise ValueError("The plan does not match the reviewed analysis and seed")
    return plan


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    build = sub.add_parser("freeze")
    for name in ("run","audit","out"):
        build.add_argument(name,type=Path)
    build.add_argument("--reassessment",type=Path,help="Manifest from a reassessment of the exact static catalog")
    sub.add_parser("verify").add_argument("binding",type=Path)
    args = parser.parse_args()
    if args.action=="verify":
        print(verify(args.binding.resolve()))
    else:
        result = freeze(args.run.resolve(),args.audit.resolve(),args.out.resolve(),
                        reassessment=args.reassessment.resolve() if args.reassessment else None)
        print(json.dumps({key:result[key] for key in ("status","gates","planned_starts")},indent=2))
        raise SystemExit(0 if result["passed"] else 2)
