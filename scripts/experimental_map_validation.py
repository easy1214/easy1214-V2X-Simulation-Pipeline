"""Static inventory, evidence rules and stochastic lane selection for CARLA experiments."""

from collections import defaultdict, deque
import hashlib
import json
import math
import random

from experimental_june_connector import audit_cubics

RULE_VERSION = 1
UNTESTED = "untested"
WARNING = "geometric_warning"
PASSED = "experimentally_successful"
PROBLEM = "experimentally_problematic"
UNCERTAIN = "inconclusive"


def lane_id(waypoint):
    if waypoint is None:
        return None
    if isinstance(waypoint, dict):
        return f"{waypoint['road_id']}:{waypoint['section_id']}:{waypoint['lane_id']}"
    return f"{waypoint.road_id}:{waypoint.section_id}:{waypoint.lane_id}"


def split_lane(key):
    return tuple(map(int, key.split(":")))


def edge_id(source, target):
    return f"{source}>{target}"


def static_inventory(root, topology):
    audit = audit_cubics(root)
    flagged = {(int(f["road"]), int(f["lane"])) for f in audit["findings"]}
    lanes = {}
    shoulders = 0
    links = []
    for road in root.findall("road"):
        road_id = int(road.get("id"))
        geometries = [child.tag for g in road.findall("planView/geometry") for child in g]
        sections = road.findall("lanes/laneSection")
        for index, section in enumerate(sections):
            begin = float(section.get("s"))
            end = float(sections[index+1].get("s") if index+1<len(sections) else road.get("length"))
            for lane in section.findall("*/lane"):
                if lane.get("type") == "shoulder":
                    shoulders += 1
                if lane.get("type") != "driving":
                    continue
                number = int(lane.get("id"))
                key = f"{road_id}:{index}:{number}"
                lanes[key] = {"start_s": begin, "end_s": end,
                              "junction": int(road.get("junction","-1")),
                              "width_polynomials": [w.attrib for w in lane.findall("width")],
                              "geometry_types": geometries,
                              "geometry_status": WARNING if (road_id,number) in flagged else UNTESTED,
                              "spawn_candidate": end-begin >= 8 and road.get("junction","-1")=="-1"}
    for junction in root.findall("junction"):
        for connection in junction.findall("connection"):
            for link in connection.findall("laneLink"):
                links.append({"junction": junction.get("id"), **connection.attrib, **link.attrib})
    edges = {}
    for source,target in sorted(set(topology)):
        if source not in lanes or target not in lanes or source == target:
            continue
        flags = [node for node in (source,target) if lanes[node]["geometry_status"] == WARNING]
        edges[edge_id(source,target)] = {"source":source,"target":target,
                                        "geometric_flags":flags,"observations":[],
                                        "status":WARNING if flags else UNTESTED}
    return {"lanes":lanes,"edges":edges,"junction_lane_links":links,
            "shoulder_lanes":shoulders,"cubic_audit":audit,
            "geometry_limitation":"Only supported constant-offset cubics are screened; unflagged is not certified."}


def allowed_edges(edges, mode):
    if mode == "baseline":
        return edges
    if mode == "conservative":
        return {key:edge for key,edge in edges.items() if edge["status"]==PASSED
                and sum(o["success"] for o in edge["observations"])>=2}
    return {key:edge for key,edge in edges.items() if edge["status"]!=PROBLEM}


def graph_statistics(lanes, edges):
    outgoing = defaultdict(set)
    incoming = defaultdict(set)
    for edge in edges.values():
        u,v = edge["source"],edge["target"]
        outgoing[u].add(v)
        incoming[v].add(u)
    remaining = set(lanes)
    components = []
    while remaining:
        seed = min(remaining)
        stack, visited = [seed], {seed}
        while stack:
            u = stack.pop()
            for v in (outgoing[u]|incoming[u])-visited:
                visited.add(v)
                stack.append(v)
        remaining -= visited
        components.append(len(visited))
    # Iteratively remove sinks. Retained lanes can reach a directed cycle.
    counts = {lane:len(outgoing[lane]) for lane in lanes}
    sinks = deque(lane for lane,count in counts.items() if not count)
    dead_ends = sorted(sinks)
    live = set(lanes)
    while sinks:
        lane = sinks.popleft()
        live.remove(lane)
        for parent in incoming[lane]:
            counts[parent] -= 1
            if counts[parent] == 0:
                sinks.append(parent)
    return {"edge_count":len(edges),"active_lanes":sum(bool(outgoing[lane] or incoming[lane]) for lane in lanes),
            "weak_component_sizes":sorted(components,reverse=True),
            "directed_dead_ends":dead_ends,"lanes_reaching_cycle":sorted(live)}


def reachable_from(start, edges):
    graph = defaultdict(list)
    for edge in edges.values():
        graph[edge["source"]].append(edge["target"])
    seen = {start}
    pending = deque([start])
    while pending:
        for successor in graph[pending.popleft()]:
            if successor not in seen:
                seen.add(successor)
                pending.append(successor)
    return seen


def test_order(lanes, edges, seed):
    """Prioritize flagged approaches, then broaden coverage without replacement."""
    rng = random.Random(seed)
    candidates = sorted(key for key,e in edges.items() if lanes[e["source"]]["spawn_candidate"])
    rng.shuffle(candidates)
    return sorted(candidates,key=lambda k: not edges[k]["geometric_flags"])


def random_prefix(start, edges, rng, window=4):
    """Choose a bounded forward walk; avoid graph sinks if a continuing branch exists."""
    path = [start]
    choices = defaultdict(list)
    for key in sorted(edges):
        edge = edges[key]
        choices[edge["source"]].append(edge["target"])
    for _ in range(window):
        next_lanes = choices[path[-1]]
        options = [lane for lane in next_lanes if choices[lane]] or next_lanes
        if not options:
            break
        path.append(rng.choice(options))
    return path


def classification(edge):
    observations = edge["observations"]
    if not observations:
        return WARNING if edge["geometric_flags"] else UNTESTED
    eligible = [o for o in observations if o["attribution"]=="local_transition_observed"]
    # Repetitions confirm a test condition, not independent samples of real traffic.
    if sum(o["failure"] for o in eligible) >= 2 and not any(o["success"] for o in eligible):
        return PROBLEM
    if eligible and all(o["success"] for o in observations):
        return PASSED
    return UNCERTAIN


def sustained(rows, condition, length=5):
    count = 0
    for row in rows:
        count = count+1 if condition(row) else 0
        if count >= length:
            return row["elapsed_s"]
    return None


def summarise_drive(rows, report, edges, excluded=()):
    positions = [r for r in rows if r["position"] is not None
                 and all(math.isfinite(x) for x in r["position"])]
    excluded = set(excluded)
    raw = [(lane_id(r["exact_driving"]),r["elapsed_s"]) for r in positions]
    visits = []
    for lane,t in raw:
        if lane is not None and (not visits or visits[-1][0]!=lane):
            visits.append((lane,t))
    ranges = {}
    for row in positions:
        wp = row["exact_driving"]
        if wp is None:
            continue
        key = lane_id(wp)
        observed = ranges.setdefault(key,[wp["s"],wp["s"],0])
        observed[0] = min(observed[0],wp["s"])
        observed[1] = max(observed[1],wp["s"])
        observed[2] += 1
    transitions = [{"id":edge_id(a,b),"time_s":t} for (a,_),(b,t) in zip(visits,visits[1:])]
    # Keep unmatched and brief observations separate from known topology edges.
    observed = [e for e in transitions if e["id"] in edges]
    loss = sustained(positions,lambda r:r["exact_driving"] is None)
    deviation = sustained(positions,lambda r:r["reference_waypoint"] is not None and
        abs(r["lateral_offset_m"])>r["reference_waypoint"]["width"]/2+0.25)
    stopped = (len(positions)>1 and positions[-1]["elapsed_s"]>=3 and
               all(r["speed_m_s"]<0.25 for r in positions
                   if r["elapsed_s"]>=positions[-1]["elapsed_s"]-2))
    fall = report.get("first_fall")
    before_fall = [r for r in positions if not fall or r["elapsed_s"]<=fall["elapsed_s"]]
    return {"fall":fall,"goal_reached":bool(report.get("goal_reached")),
            "lane_loss_s":loss,"deviation_s":deviation,"stuck":stopped,
            "invalid_frames":len(rows)-len(positions),"collisions":report.get("collision_events"),
            "duration_s":positions[-1]["elapsed_s"] if positions else 0,
            "distance_before_fall_m":sum(math.dist(a["position"][:2],b["position"][:2])
                                         for a,b in zip(before_fall,before_fall[1:])),
            "lanes":visits,"section_station_ranges":ranges,"unique_roads":len({split_lane(lane)[0] for lane,_ in visits}),
            "observed_transitions":observed,
            "unmatched_transitions":[e for e in transitions if e["id"] not in edges],
            "excluded_entries":[e for e in observed if e["id"] in excluded],
            "finish_reason":report.get("navigation_finish"),"intent_warnings":report.get("intent_warnings",[])}


def observation(key, result, conditions):
    entries = [item["time_s"] for item in result["observed_transitions"] if item["id"]==key]
    fall = result["fall"]
    failure = bool(fall and any(0 <= fall["elapsed_s"]-entry <= 4 for entry in entries))
    success = bool(entries and result["goal_reached"] and not any((
        fall,result["collisions"],result["invalid_frames"],result["lane_loss_s"] is not None,
        result["deviation_s"] is not None)))
    attribution = ("local_transition_observed" if entries and (failure or success)
                   and not result["invalid_frames"] else "not_isolated")
    return {"conditions":conditions,"attribution":attribution,"entry_times_s":entries,
            "failure":failure,"success":success,"metrics":result}


def section_evidence(lanes, edges):
    """Classify measured station intervals without inheriting adjacent edge failures."""
    records = {lane: {"status": geometry["geometry_status"],"intervals": []}
               for lane,geometry in lanes.items()}
    for edge in edges.values():
        for probe in edge["observations"]:
            for key,values in probe["metrics"].get("section_station_ranges",{}).items():
                if key not in records:
                    continue
                evidence = records[key]
                state = PASSED if probe["success"] and values[1]-values[0]>=1.0 else UNCERTAIN
                evidence["intervals"].append({"trial":probe["conditions"]["trial"],"s_min":values[0],
                                              "s_max":values[1],"samples":values[2],"status":state})
                if state == PASSED or evidence["status"] == UNTESTED:
                    evidence["status"] = state
    return records


def profile_key(profile):
    encoded = json.dumps(profile,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def require_compatible(document, profile):
    if (document.get("rule_version")!=RULE_VERSION or document.get("profile")!=profile
            or document.get("profile_sha256")!=profile_key(profile)):
        raise ValueError("Incompatible map validation profile or rule version")
