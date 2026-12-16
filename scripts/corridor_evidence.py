"""Measure local mobility evidence and rank directed experimental corridors."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
import math
import random

from experimental_map_validation import edge_id, graph_statistics, lane_id
from experimental_spawn_selection import adjacency, closure, finite_distance_before_sink, strong_components
from transfer_mobility_evidence import measured_transitions

RULES = dict(version=1,guard_s=1.,guard_m=8.,area_radius_m=15.,min_segment_s=2.,
             min_segment_m=12.,max_relative_height_m=.6,min_relative_height_m=-.35,
             min_speed_m_s=.25,proposed_distance_m=500.,spawn_clearance_m=75.,seed=26551)
ERRORS = {"collision","first_lateral_outlier","loss_of_exact_waypoint","sustained_lateral_departure",
          "vertical_fall","no_vehicle_xy_ray_hit","recording_end","prolonged_stop","no_allowed_continuation"}


def positive_segments(rows, attempt, edges):
    """Use complete collision logs and contiguous, supported motion away from adverse events."""
    if not rows or attempt["collisions"] is None:
        return []
    events = [e["time_s"] for e in attempt["summary"]["events"]
              if e["kind"] in ERRORS and e["time_s"] is not None]
    station = [0.]
    for a,b in zip(rows,rows[1:]):
        p,q = a["position"],b["position"]
        station.append(station[-1]+(math.dist(p[:2],q[:2]) if p is not None and q is not None else 0))
    times = [r["elapsed_s"] for r in rows]
    # Merge exclusion intervals in index space, combining time and traveled distance.
    delta = [0]*(len(rows)+1)
    for t in events:
        idx = min(bisect_left(times,t-1e-7),len(rows)-1)
        lo = min(bisect_left(times,t-RULES["guard_s"]),bisect_left(station,station[idx]-RULES["guard_m"]))
        hi = max(bisect_right(times,t+RULES["guard_s"]),bisect_right(station,station[idx]+RULES["guard_m"]))
        delta[lo]+=1
        delta[hi]-=1
    segments = []
    current=[]
    blocked=0
    for i,r in enumerate(rows):
        blocked+=delta[i]
        exact=r["exact_driving"]
        known_surface=(r["raycasts"] or {}).get("vehicle_xy",{}).get("hits")
        height=r["road_relative_height_m"]
        lateral=r["lateral_offset_m"]
        valid=(not blocked and r["position"] is not None and all(map(math.isfinite,r["position"]))
               and exact is not None and r["status"]=="normal" and r["speed_m_s"]>=RULES["min_speed_m_s"]
               and height is not None and RULES["min_relative_height_m"]<=height<=RULES["max_relative_height_m"]
               and lateral is not None and abs(lateral)<=exact["width"]/2 and known_surface!=[])
        if current and valid:
            prev=rows[current[-1]]
            a,b=lane_id(prev["exact_driving"]),lane_id(exact)
            valid=r["frame"]==prev["frame"]+1 and (a==b or edge_id(a,b) in edges)
        if not valid:
            if current:
                segments.append(current)
            current=[]
        else:
            current.append(i)
    if current:
        segments.append(current)

    records=[]
    for group in segments:
        a,b=group[0],group[-1]
        duration=times[b]-times[a]
        distance=station[b]-station[a]
        if duration<RULES["min_segment_s"] or distance<RULES["min_segment_m"]:
            continue
        selected=[rows[i] for i in group]
        intervals={}
        for r in selected:
            wp=r["exact_driving"]
            key=lane_id(wp)
            limits=intervals.setdefault(key,[wp["s"],wp["s"]])
            limits[0]=min(limits[0],wp["s"])
            limits[1]=max(limits[1],wp["s"])
        confirmed,_=measured_transitions(selected,edges)
        heights=[r["road_relative_height_m"] for r in selected]
        records.append(dict(trial=attempt["id"],start_frame=rows[a]["frame"],end_frame=rows[b]["frame"],
                      start_s=times[a],end_s=times[b],distance_m=distance,intervals=intervals,
                      directed_edges=sorted({t["id"] for t in confirmed}),collision_free=True,
                      surface_hits=sum(bool((r["raycasts"] or {}).get("vehicle_xy",{}).get("hits")) for r in selected),
                      frames=len(selected),max_lateral_m=max(abs(r["lateral_offset_m"]) for r in selected),
                      speed_range_m_s=[min(r["speed_m_s"] for r in selected),max(r["speed_m_s"] for r in selected)],
                      relative_height_range_m=[min(heights),max(heights)],
                      start_position=rows[a]["position"],end_position=rows[b]["position"]))
    return records


def observations(rows,attempt,edges):
    events = attempt["summary"]["events"]
    pos = [r for r in rows if r["position"] is not None]
    regions=[]
    # One spatial observation per type and trial. Persistent callbacks are not repeated votes.
    for kind in ("collision","first_lateral_outlier","sustained_lateral_departure","vertical_fall","prolonged_stop"):
        event = next((e for e in events if e["kind"]==kind and e["time_s"] is not None),None)
        if event and pos:
            row=min(pos,key=lambda r:abs(r["elapsed_s"]-event["time_s"]))
            regions.append(dict(trial=attempt["id"],kind=kind,position=row["position"],
                                time_s=event["time_s"],frame=row["frame"]))
    transitions,_=measured_transitions(rows,edges)
    flagged=next((t for t in transitions if edges[t["id"]]["geometric_features"]),None)
    return dict(trial=attempt["id"],regions=regions,first_flagged_transition=flagged,
                planned=attempt["case"]["path"],observed=[t["id"] for t in transitions],
                events=events,last_pose=pos[-1] if pos else None,
                positive=positive_segments(rows,attempt,edges))


def point_segment_distance(p,a,b):
    dx,dy=b[0]-a[0],b[1]-a[1]
    length=dx*dx+dy*dy
    t=max(0.,min(1.,((p[0]-a[0])*dx+(p[1]-a[1])*dy)/length)) if length else 0.
    return math.hypot(p[0]-a[0]-t*dx,p[1]-a[1]-t*dy)


def regional_risk(inventory,polylines,regions):
    mapped={}
    for key,lane in inventory["lanes"].items():
        a,b=lane["endpoint_positions_m"]
        line=[v for v in [a,*polylines[key],b] if v is not None]
        nearby=sorted({r["trial"] for r in regions if any(point_segment_distance(r["position"],u,v)
                          <=RULES["area_radius_m"] for u,v in zip(line,line[1:]))})
        if nearby:
            mapped[key]=nearby
    return mapped


def network_view(inventory,edges):
    lanes=inventory["lanes"]
    lengths={k:v["end_s"]-v["start_s"] for k,v in lanes.items()}
    f,b=adjacency(lanes,edges)
    finite=finite_distance_before_sink(f,b,lengths)
    scc=strong_components(f,b)
    starts={}
    for key,c in inventory["assessment"]["candidates"].items():
        if c["position_m"] is None or not f[key]:
            continue
        reached=closure(key,f)
        _,lane,station=c["spawn"]
        consumed=station-lanes[key]["start_s"] if lane<0 else lanes[key]["end_s"]-station
        starts[key]=dict(reached=len(reached),branches=sum(len(f[k])>1 for k in reached),
                         cycle_reachable=key not in finite,
                         finite_m=max(0.,finite[key]-consumed) if key in finite else None)
    stats=graph_statistics(lanes,edges)
    stats.pop("lanes_reaching_cycle")
    return dict(**stats,strong_sizes=[len(c) for c in scc],candidate_capacity=starts,
                states_reaching_cycle=len(lanes)-len(finite)), finite


def route_probe(start,stem_m,forward,lengths,ranking,rng,minimum=500.):
    """Bounded beam search for a real directed witness with no repeated section."""
    beam=[(0.,stem_m,(start,))]
    for _ in range(72):
        next_beam=[]
        for penalty,meters,path in beam:
            if meters>=minimum and forward[path[-1]] and len(path)>2:
                return path,meters
            for successor in sorted(forward[path[-1]]):
                if successor in path:
                    continue
                weight=ranking[edge_id(path[-1],successor)]
                next_beam.append((penalty+weight+rng.random()*.15,meters+lengths[successor],(*path,successor)))
        if not next_beam:
            break
        beam=sorted(next_beam,key=lambda item:(item[0]-item[1]/100,item[2]))[:12]
    return None


def build_plan(inventory,polylines,analyses,excluded):
    all_edges=inventory["edges"]
    lanes=inventory["lanes"]
    confirmed={k:v for k,v in all_edges.items() if k not in excluded}
    regions=[r for a in analyses for r in a["regions"]]
    near=regional_risk(inventory,polylines,regions)
    positive=defaultdict(set)
    lane_support=defaultdict(set)
    for analysis in analyses:
        for record in analysis["positive"]:
            for key in record["directed_edges"]:
                positive[key].add(record["trial"])
            for key,(a,b) in record["intervals"].items():
                if b-a>=1.:
                    lane_support[key].add(record["trial"])
    cautious={k:e for k,e in confirmed.items() if e["source"] not in near and e["target"] not in near}
    network={}
    for key,e in (("confirmed_exclusions_only",confirmed),("regional_sensitivity",cautious),
                  ("positive_only",{k:e for k,e in confirmed.items() if k in positive})):
        network[key],_=network_view(inventory,e)
    # Within this experiment skip spatial-risk areas and obvious abrupt joins.
    severe={"turnaround_candidate","sampled_endpoint_separation","cubic_lane_offset","narrow_width"}
    permitted={k:e for k,e in cautious.items() if not severe.intersection(e["geometric_features"])}
    network["trial_graph"],finite=network_view(inventory,permitted)
    forward,_=adjacency(lanes,permitted)
    lengths={k:v["end_s"]-v["start_s"] for k,v in lanes.items()}
    ranking={key:1.6*bool(e["geometric_features"])-2.4*bool(positive.get(key))
             for key,e in permitted.items()}
    rng=random.Random(RULES["seed"])
    pool=[]
    by_start=inventory["assessment"]["candidates"]
    for key,candidate in sorted(network["trial_graph"]["candidate_capacity"].items()):
        if candidate["finite_m"] is not None and candidate["finite_m"]<RULES["proposed_distance_m"]:
            continue
        pose=by_start[key]
        spawn=pose["spawn"]
        remaining=(lanes[key]["end_s"]-spawn[2] if spawn[1]<0 else spawn[2]-lanes[key]["start_s"])
        witness=route_probe(key,remaining,forward,lengths,ranking,rng,RULES["proposed_distance_m"])
        if witness:
            path,meters=witness
            ids=[edge_id(a,b) for a,b in zip(path,path[1:])]
            signal=sum(bool(positive.get(e)) for e in ids)
            target=next((idx for idx,e in enumerate(ids[:3]) if e in positive),0)
            pool.append(dict(start_lane=key,spawn=spawn,position_m=pose["position_m"],
                             path=list(path[:target+2]),target_edge=ids[target],witness=list(path),
                             nominal_m=meters,section_supported=bool(lane_support.get(key)),
                             positive_edges_on_witness=signal,branches=candidate["branches"],
                             available_sections=candidate["reached"],cycle=candidate["cycle_reachable"],
                             curve_lanes=[k for k in path if lanes[k]["junction"]!=-1
                                          and set(lanes[k]["geometry_types"])!={"line"}]))
    cases=[]
    rng.shuffle(pool)
    while len(cases)<6:
        eligible=[]
        for c in pool:
            separation=min((math.dist(c["position_m"],p["position_m"]) for p in cases),default=100.)
            if separation>=RULES["spawn_clearance_m"]:
                # Favor broad spatial coverage and observed positive edges in the early prefix.
                score=(min(separation,330.)/65+3*(c["target_edge"] in positive)+c["section_supported"]
                       +min(2,c["positive_edges_on_witness"])/2+bool(c["branches"]))
                eligible.append((score,c))
        if not eligible:
            break
        case=max(eligible,key=lambda v:v[0])[1]
        cases.append(dict(case,id=f"C{len(cases)+1:02d}",seed=rng.randrange(1,2**31)))
    return dict(cases=cases,trial_edge_ids=sorted(permitted),excluded=sorted(excluded),network=network,
                regions=regions,spatial_risk_lanes=near,
                edge_support={k:sorted(v) for k,v in sorted(positive.items())},
                lane_support={k:sorted(v) for k,v in sorted(lane_support.items())},candidate_count=len(pool))
