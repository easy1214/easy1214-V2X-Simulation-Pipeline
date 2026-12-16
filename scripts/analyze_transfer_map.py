"""Static map-specific admission analysis and a frozen single-vehicle test plan."""

import argparse
from collections import Counter, defaultdict, deque
import json
import math
from pathlib import Path
import random
from statistics import median

from diagnose_carla_map import xyz
from experimental_map_validation import graph_statistics, lane_id, split_lane, static_inventory
from experimental_spawn_selection import adjacency, assess_network
from map_manifest import file_identity, read_xml, scene_identity, write_manifest

VERSION = 1
RULES = dict(min_width_m=2.6,tight_reference_radius_m=8.,join_gap_m=1.,heading_change_deg=45.,
             turn_deg=135.,endpoint_inset_m=.15,capacity_m=500.,seed=26501,lookahead_edges=7)


def osm_inventory(root):
    bounds = root.find("bounds")
    if bounds is None or root.get("version")!="0.6":
        raise ValueError("Expected OSM 0.6 export with geographic bounds")
    keys = "minlat minlon maxlat maxlon".split()
    declared = {k:float(bounds.get(k)) for k in keys}
    if (not -90<=declared["minlat"]<declared["maxlat"]<=90
            or not -180<=declared["minlon"]<declared["maxlon"]<=180):
        raise ValueError("Invalid OSM bounds")
    objects = {kind:{item.get("id"):item for item in root.findall(kind)}
               for kind in ("node","way","relation")}
    if any(len(by_id)!=len(root.findall(kind)) or None in by_id for kind,by_id in objects.items()):
        raise ValueError("Missing or repeated OSM object ID")
    points = [(float(n.get("lat")),float(n.get("lon"))) for n in objects["node"].values()]
    if not points or any(not (-90<=lat<=90 and -180<=lon<=180) for lat,lon in points):
        raise ValueError("Missing or invalid OSM nodes")
    if any(ref.get("ref") not in objects["node"] for way in objects["way"].values() for ref in way.findall("nd")):
        raise ValueError("Unresolved OSM way node")
    missing = Counter(ref.get("type") for relation in objects["relation"].values()
                      for ref in relation.findall("member")
                      if ref.get("ref") not in objects.get(ref.get("type"),{}))
    building_count = sum(item.find("tag[@k='building']") is not None
                         for kind in ("way","relation") for item in objects[kind].values())
    return dict(declared=declared,actual_node_bounds=dict(zip(keys,(
                    min(p[0] for p in points),min(p[1] for p in points),
                    max(p[0] for p in points),max(p[1] for p in points)))),
                counts={kind:len(items) for kind,items in objects.items()},
                highway_ways=dict(Counter(tag.get("v") for w in objects["way"].values()
                                          for tag in w.findall("tag[@k='highway']"))),
                building_tags=building_count,missing_relation_members=dict(missing))


def bind(run):
    run = run.resolve()
    document = json.loads((run/"map_manifest.json").read_text())
    osm = file_identity(run/"map.osm",run)
    base = file_identity(run/"map.xodr",run)
    selected = document["carla_load"]["selected"]
    variant = "map_with_shoulders.xodr" if document["shoulders"]["enabled"] else "map.xodr"
    xodr = file_identity(run/variant,run)
    expected = document["shoulders"].get("artifact") if document["shoulders"]["enabled"] else base
    if (document["osm"]["archive"]!=osm or document["opendrive"]!=base
            or selected!=xodr or expected!=xodr):
        raise ValueError("Archived input or selected OpenDRIVE differs from manifest")
    scene = scene_identity(run/document["sionna_scene"]["xml"]["path"],run)
    if any(document["sionna_scene"].get(k)!=v for k,v in scene.items()):
        raise ValueError("Scene or referenced assets differ from manifest")
    return dict(osm_sha256=osm["sha256"],xodr_sha256=xodr["sha256"],scene_sha256=scene["sha256"])


def check_binding(artifact,identity):
    if artifact.get("schema_version")!=VERSION or artifact.get("identity")!=identity:
        raise ValueError("Analysis belongs to different map artifacts")


def load_plan(run,out):
    identity = bind(run)
    artifact = json.loads((out/"analysis.json").read_text())
    plan = json.loads((out/"test_plan.json").read_text())
    check_binding(artifact,identity)
    check_binding(plan,identity)
    if plan["analysis_sha256"]!=file_identity(out/"analysis.json")["sha256"]:
        raise ValueError("Test plan belongs to a different analysis")
    return plan


def width_min(widths,length):
    """Minimum of the occupied portions of the OpenDRIVE width polynomials."""
    values = []
    for i,poly in enumerate(widths):
        start = float(poly["sOffset"])
        limit = float(widths[i+1]["sOffset"]) if i+1<len(widths) else length
        a,b,c,d = (float(poly[k]) for k in ("a","b","c","d"))
        span = limit-start
        if span<0 or (i==0 and abs(start)>1e-8):
            return None
        stations = [0.,span]
        discriminant = (2*c)**2-12*d*b
        if d and discriminant>=0:
            stations.extend(x for x in ((-2*c+math.sqrt(discriminant))/(6*d),
                                         (-2*c-math.sqrt(discriminant))/(6*d)) if 0<x<span)
        elif not d and c and 0<-b/(2*c)<span:
            stations.append(-b/(2*c))
        values.extend(a+s*(b+s*(c+s*d)) for s in stations)
    return min(values,default=None)


def lane_screen(root,inventory):
    roads = {int(r.get("id")):r for r in root.findall("road")}
    for key,lane in inventory["lanes"].items():
        road = roads[split_lane(key)[0]]
        types = set(lane["geometry_types"])
        width = width_min(lane["width_polynomials"],lane["end_s"]-lane["start_s"])
        k = [abs(float(g.get("curvature"))) for g in road.findall("planView/geometry/arc")]
        radius = 1/max(k) if k and max(k)>0 else None
        metrics = []
        if lane["geometry_status"]=="geometric_warning":
            metrics.append("cubic_lane_offset")
        if width is not None and width<RULES["min_width_m"]:
            metrics.append("narrow_width")
        if radius is not None and radius<RULES["tight_reference_radius_m"]:
            metrics.append("tight_reference_arc")
        lane.update(width_min_m=width,reference_arc_radius_min_m=radius,
                    road_types=sorted({t.get("type","unknown") for t in road.findall("type")}),
                    risk_flags=metrics,curvature_coverage=(
                        "reference_line_and_arc" if types and types<={"line","arc"} else
                        "partial_cubic_screen" if "paramPoly3" in types else "unsupported_or_unknown"))
    return roads


def endpoint(mapper,key,lane,at_end):
    road,_,number = split_lane(key)
    forward = (number<0)==at_end
    inset = min(RULES["endpoint_inset_m"],(lane["end_s"]-lane["start_s"])/3)
    s = lane["end_s"]-inset if forward else lane["start_s"]+inset
    p = mapper.get_waypoint_xodr(road,number,s)
    return p if p is not None and lane_id(p)==key else None


def analyze(root,mapper,osm=None):
    topology = [(lane_id(a),lane_id(b)) for a,b in mapper.get_topology()
                if str(a.lane_type)==str(b.lane_type)=="Driving"]
    inventory = static_inventory(root,topology)
    lanes,edges = inventory["lanes"],inventory["edges"]
    if not lanes or not edges:
        raise ValueError("Empty CARLA Driving graph")
    roads = lane_screen(root,inventory)
    classes = defaultdict(set)
    if osm is not None:
        for way in osm.findall("way"):
            tags = {t.get("k"):t.get("v") for t in way.findall("tag")}
            if tags.get("name") and tags.get("highway"):
                classes[tags["name"]].add(tags["highway"])
    ends = {key:(endpoint(mapper,key,value,False),endpoint(mapper,key,value,True)) for key,value in lanes.items()}
    for key,lane in lanes.items():
        name = roads[split_lane(key)[0]].get("name","")
        lane["road_name"] = name
        matching = classes.get(name,set())
        lane["osm_highway_from_name"] = next(iter(matching)) if len(matching)==1 else None
        a,b = ends[key]
        lane["endpoint_positions_m"] = [xyz(p.transform.location) if p is not None else None for p in (a,b)]
    for edge in edges.values():
        u,v = edge["source"],edge["target"]
        a,b = ends[u][1],ends[v][0]
        flags = sorted(set(lanes[u]["risk_flags"]+lanes[v]["risk_flags"]))
        if a is not None and b is not None:
            gap = math.dist(xyz(a.transform.location),xyz(b.transform.location))
            turn = abs(math.remainder(b.transform.rotation.yaw-a.transform.rotation.yaw,360))
            if gap>RULES["join_gap_m"]:
                flags.append("sampled_endpoint_separation")
            if turn>=RULES["heading_change_deg"]:
                flags.append("abrupt_heading_change")
            if turn>=RULES["turn_deg"]:
                flags.append("turnaround_candidate")
        else:
            gap = turn = None
        edge.update(geometric_features=flags,endpoint_gap_m=gap,heading_change_deg=turn,
                    geometry_status="warning" if flags else "sampled_no_flag" if gap is not None else "unknown",
                    mobility_status="untested")
    assessment = assess_network(lanes,edges,RULES["capacity_m"])
    for key,start in assessment["candidates"].items():
        point = mapper.get_waypoint_xodr(*start["spawn"])
        start["position_m"] = xyz(point.transform.location) if point is not None and lane_id(point)==key else None
        start["risk_flags"] = lanes[key]["risk_flags"]
        start["eligible"] = start["eligible"] and start["position_m"] is not None
    outgoing,incoming = adjacency(lanes,edges)
    inventory["junction_connectors"] = sorted(key for key,lane in lanes.items() if lane["junction"]!=-1)
    inventory["sources"] = sorted(key for key,preds in incoming.items() if not preds)
    for key,lane in lanes.items():
        lane["out_degree"] = len(outgoing[key])
        lane["in_degree"] = len(incoming[key])
    # CARLA may suppress intermediate connector pairs; compare explicit junction lane identities.
    driving_pairs = {(split_lane(a)[0],split_lane(a)[2],split_lane(b)[0],split_lane(b)[2])
                     for a,b in topology}
    junction_pairs = {(int(j["incomingRoad"]),int(j["from"]),int(j["connectingRoad"]),int(j["to"]))
                      for j in inventory["junction_lane_links"] if "incomingRoad" in j and "connectingRoad" in j}
    road_lane_keys = {(split_lane(k)[0],split_lane(k)[2]) for k in lanes}
    driving_links = {j for j in junction_pairs if j[:2] in road_lane_keys and j[2:] in road_lane_keys}
    inventory.update(network=graph_statistics(lanes,edges),assessment=assessment,roads=len(roads),
                     junctions=len(root.findall("junction")),raw_driving_topology=len(set(topology)),
                     junction_comparison=dict(xodr_unique=len(junction_pairs),xodr_driving=len(driving_links),
                         matched=len(driving_pairs&driving_links),xodr_only=sorted(driving_links-driving_pairs),
                         carla_only=sorted(j for j in driving_pairs-driving_links if roads[j[2]].get("junction","-1")!="-1")))
    return inventory


def plan_cases(inventory,identity, *, seed=RULES["seed"], limit=8, positive_edges=(), excluded_edges=(),
               qualify=None, minimum_separation_m=0.):
    lanes,edges = inventory["lanes"],inventory["edges"]
    edges = {k:v for k,v in edges.items() if k not in excluded_edges}
    graph,reverse = adjacency(lanes,edges)
    assessment = inventory["assessment"]
    if excluded_edges:
        # A previously long corridor can become a dead end once known exclusions apply.
        filtered=assess_network(lanes,edges,RULES["capacity_m"])
        assessment=dict(filtered,candidates={key:dict(start,eligible=start["eligible"] and
                         filtered["candidates"].get(key,{}).get("eligible",False))
                         for key,start in assessment["candidates"].items()})
    scc = {k:i for i,group in enumerate(assessment["policies"]["baseline"]["strong_components"]) for k in group}
    weak = {}
    for key in sorted(lanes):
        if key in weak:
            continue
        pending = [key]
        while pending:
            v = pending.pop()
            if v not in weak:
                weak[v] = key
                pending.extend((*graph[v],*reverse[v]))
    eligible = [p for p in assessment["candidates"].values() if p["eligible"]]
    middle = [median(p["position_m"][k] for p in eligible) for k in (0,1)] if eligible else None
    rng = random.Random(seed)
    pool = []
    for start,item in assessment["candidates"].items():
        if not item["eligible"]:
            continue
        pending = deque([(start,)])
        seen = {start}
        while pending:
            path = pending.popleft()
            if len(path)>1:
                a,b = path[-2:]
                edge = edges[f"{a}>{b}"]
                lane = lanes[b]
                tags = set(lane["road_types"])
                local_class = lanes[start].get("osm_highway_from_name")
                if local_class is not None:
                    tags.add(f"osm_highway:{local_class}")
                if lane["junction"]!=-1:
                    tags.add("junction")
                tags.add("straight" if set(lane["geometry_types"])=={"line"} else "curved_or_mixed")
                if edge["geometric_features"]:
                    tags.add("risk")
                if "straight" in tags and "risk" not in tags:
                    tags.add("straight_control")
                if "curved_or_mixed" in tags and "risk" not in tags:
                    tags.add("curve_control")
                prefix_m = sum(lanes[k]["end_s"]-lanes[k]["start_s"] for k in path[:-1])
                if prefix_m<=250:
                    sector = "".join("+" if x>=origin else "-" for x,origin in zip(item["position_m"][:2],middle))
                    candidate=dict(start_lane=start,spawn=item["spawn"],position_m=item["position_m"],path=path,
                                   target_edge=f"{a}>{b}",tags=sorted(tags),scc=scc[start],
                                   weak_component=weak[start],sector=sector,prefix_upper_m=prefix_m)
                    evidence=qualify(candidate) if qualify else {}
                    if evidence is not None:
                        pool.append({**candidate,**evidence})
            if len(path)<=RULES["lookahead_edges"]:
                for successor in sorted(set(graph[path[-1]])-seen):
                    seen.add(successor)
                    pending.append((*path,successor))
    cases = []
    used_positions,covered,components,used_edges,starts = [],set(),set(),set(),set()
    weak_seen,sector_seen = set(),set()
    rng.shuffle(pool)
    priorities = ("risk","straight_control","curve_control","risk",None,None,None,None)
    for priority in priorities[:limit]:
        choices = [p for p in pool if p["start_lane"] not in starts and p["target_edge"] not in used_edges
                   and all(math.dist(p["position_m"][:2],pos[:2])>=minimum_separation_m for pos in used_positions)]
        if not choices:
            break
        def score(item):
            separation = min((math.dist(item["position_m"],p) for p in used_positions),default=100.)
            return (25*(priority in item["tags"])+4*(item["scc"] not in components)
                    +8*(item["weak_component"] not in weak_seen)+5*(item["sector"] not in sector_seen)
                    +len(set(item["tags"])-covered)+min(5,separation/65)
                    +2*(item["target_edge"] in positive_edges)-item["prefix_upper_m"]/300)
        winner = max(choices,key=score)
        cases.append(dict(winner,id=f"D{len(cases)+1:02d}",seed=rng.randrange(1,2**31),
                          purpose="reach intended edge; continue only on graph",status="planned"))
        starts.add(winner["start_lane"])
        covered.update(winner["tags"])
        components.add(winner["scc"])
        weak_seen.add(winner["weak_component"])
        sector_seen.add(winner["sector"])
        used_edges.add(winner["target_edge"])
        used_positions.append(winner["position_m"])
    if not cases:
        raise ValueError("No plausible test route under the declared graph bounds")
    return dict(schema_version=VERSION,identity=identity,max_runs=12,seconds=60,step_s=.05,
                speed_kmh=30,minimum_distance_m=300,expected_frames=1200,recovery=False,
                vehicle="vehicle.tesla.model3",weather="ClearNoon",traffic_lights="unmodified",
                one_tick_client=True,minimum_host_available_gib=8,maximum_owned_rss_gib=12,
                sectors_around_median_xy=middle,
                criteria=["complete finite frames","planned directed edge observed","no collision",
                          "no relevant departure or fall","no early ending","at least 300 m"],
                per_case_wall_s=95,batch_wall_s=1200,carla_single_server=True,
                discovery=cases,repeat_rules=dict(problem_max=2,success_max=2,
                    selection="first two independently attributable nontechnical problems and first two successes; reuse matched seed/start",
                    technical_timeout_is_not_mobility_evidence=True),executed=False)


def make_analysis(run,out):
    import carla

    identity = bind(run)
    out.mkdir(exist_ok=False)
    manifest = json.loads((run/"map_manifest.json").read_text())
    xodr = run/manifest["carla_load"]["selected"]["path"]
    mapper = carla.Map("transfer_analysis",xodr.read_text())
    osm = read_xml(run/"map.osm","osm")
    integrity = osm_inventory(osm)
    inventory = analyze(read_xml(xodr,"OpenDRIVE"),mapper,osm)
    artifact = dict(schema_version=VERSION,identity=identity,rules=RULES,inventory=inventory,
                    osm_inventory=integrity,
                    initial_mobility_evidence=dict(status="untested",excluded_edges=[],observations=[]),
                    pending=["targeted vehicle drives","physical mesh support under movement","coordinate acceptance"])
    write_manifest(out/"analysis.json",artifact)
    waypoints = defaultdict(list)
    for w in mapper.generate_waypoints(3.):
        if lane_id(w) in inventory["lanes"]:
            waypoints[lane_id(w)].append([w.s,xyz(w.transform.location)])
    write_manifest(out/"polylines.json",{k:[p for _,p in sorted(
        waypoints[k],key=lambda item:item[0],reverse=split_lane(k)[2]>0)] for k in inventory["lanes"]})
    return mapper,artifact


def main(run,out,reference=None):
    import carla

    mapper,artifact = make_analysis(run,out)
    inventory = artifact["inventory"]
    plan = plan_cases(inventory,artifact["identity"])
    plan["analysis_sha256"] = file_identity(out/"analysis.json")["sha256"]
    write_manifest(out/"test_plan.json",plan)
    load_plan(run,out)
    if reference is not None:
        old = carla.Map("reference_analysis",reference.read_text())
        old_inventory = analyze(read_xml(reference,"OpenDRIVE"),old)
        write_manifest(out/"comparison.json",{"eimsbuettel":summary(mapper,inventory),
                                              "reference":summary(old,old_inventory),
                                              "reference_xodr":file_identity(reference)})


def summary(mapper,inventory):
    i = inventory
    lanes,edges = i["lanes"],i["edges"]
    b = i["assessment"]["policies"]["baseline"]
    candidates = [s for s in i["assessment"]["candidates"].values() if s["eligible"]]
    points = [xyz(w.transform.location) for w in mapper.generate_waypoints(5.) if str(w.lane_type)=="Driving"]
    return dict(roads=i["roads"],junctions=i["junctions"],sections=len(lanes),edges=len(edges),
                connectors=len(i["junction_connectors"]),driving_bounds_m=[[min(v),max(v)] for v in zip(*points)],
                weak_sizes=i["network"]["weak_component_sizes"],strong_count=len(b["strong_components"]),
                largest_strong_sizes=[len(c) for c in b["strong_components"] if len(c)>1][:10],
                sinks=len(b["sinks"]),sources=len(i["sources"]),branch_sections=b["branch_sections"],
                sections_reaching_cycle=b["sections_reaching_cycle"],eligible_starts=len(candidates),
                candidate_reach_range=[min(reach),max(reach)] if (reach:=[s["reachable_sections"] for s in candidates]) else None,
                flagged_edges=sum(bool(e["geometric_features"]) for e in edges.values()),
                flag_counts=dict(Counter(flag for e in edges.values() for flag in e["geometric_features"])),
                curvature_coverage=dict(Counter(l["curvature_coverage"] for l in lanes.values())))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--reference-xodr",type=Path)
    p.add_argument("--verify",action="store_true",help="Verify an existing analysis and test-plan binding")
    a=p.parse_args()
    if a.verify:
        load_plan(a.run,a.output)
    else:
        main(a.run,a.output,a.reference_xodr)
