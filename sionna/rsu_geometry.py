"""Roadside experiment using verified sampled road cross-sections."""

import math

import mitsuba as mi
import numpy as np

from communication_scenario import select_rsu
from validate_coordinate_alignment import load_meshes, surface_hits


def mesh_arrays(mesh):
    params=mi.traverse(mesh)
    return (np.asarray(params["vertex_positions"]).reshape(-1,3),
            np.asarray(params["faces"]).reshape(-1,3))


def footprint_distance(point, segments):
    a,b=segments[:,0],segments[:,1]
    delta=b-a
    denom=np.sum(delta*delta,axis=1)
    t=np.divide(np.sum((point-a)*delta,axis=1),denom,out=np.zeros_like(denom),where=denom>0)
    return float(np.min(np.linalg.norm(point-a-np.clip(t,0,1)[:,None]*delta,axis=1)))


def audit_fixed_station(scene_file, transform, station, height_m):
    """Recheck the bound roadside anchor without selecting a new position."""
    meshes=load_meshes(scene_file)
    roads=mi.load_dict({"type":"scene",**{k:v for k,v in meshes.items() if "_roads_" in k}})
    roofs=mi.load_dict({"type":"scene",**{k:v for k,v in meshes.items() if "buildings-roof" in k}})
    up=transform.export.direction(None,[0,0,1])
    ground,antenna,anchor=map(np.asarray,(station["ground"],station["antenna"],station["road_anchor"]))
    road_hits,road=surface_hits(roads,[anchor,ground],up)
    roof_hits,_=surface_hits(roofs,[ground,antenna],up)
    offset=float((road[0]-ground)@up) if road_hits[0] else None
    checks=dict(preset_accepted=station["status"]=="ok",height=station["height_m"]==height_m and
                np.allclose(antenna-ground,height_m*up,rtol=0,atol=1e-8),
                supported_anchor=bool(road_hits[0]) and abs(offset)<=.05,
                roadside=not bool(road_hits[1]),outside_buildings=not bool(roof_hits.any()))
    return dict(passed=bool(all(checks.values())),checks={k:bool(v) for k,v in checks.items()},
                ground_to_road_residual_m=offset)


def place_rsu(scene_file, transform, meta, observations, height_m):
    meshes=load_meshes(scene_file)
    road_meshes={k:v for k,v in meshes.items() if "_roads_" in k}
    roof_meshes={k:v for k,v in meshes.items() if "buildings-roof" in k}
    if not road_meshes or not roof_meshes:
        raise ValueError("Road and building meshes are required")
    roads=mi.load_dict({"type":"scene",**road_meshes})
    roofs=mi.load_dict({"type":"scene",**roof_meshes})
    up=transform.export.direction(None,[0,0,1])
    road_shift=np.asarray(meta["road_placement_sionna_m"])
    horizontal=lambda xyz: transform.export.inverse(xyz)[...,:2]
    road_points=np.concatenate([horizontal(mesh_arrays(m)[0]) for m in road_meshes.values()])
    low,high=road_points.min(0),road_points.max(0)
    center=(low+high)/2
    roof_edges=[]
    for mesh in roof_meshes.values():
        pos,faces=mesh_arrays(mesh)
        triangles=horizontal(pos)[faces]
        roof_edges.extend(triangles[:,[j,(j+1)%3]] for j in range(3))
    roof_edges=np.concatenate(roof_edges)
    references=[]
    for index,(vehicles,issues) in enumerate(observations):
        if index%20:
            continue
        for key in sorted(vehicles):
            lane=vehicles[key].get("exact_driving")
            if key not in issues and lane:
                references.append((index,key,lane))
    if not references:
        raise ValueError("No driving references for RSU search")
    positions=np.array([lane["position"] for _,_,lane in references])
    yaw=np.radians([lane["yaw"] for _,_,lane in references])
    side=transform.direction(positions,np.column_stack((-np.sin(yaw),np.cos(yaw),np.zeros_like(yaw))))
    side/=np.linalg.norm(side,axis=1)[:,None]
    anchors=transform.forward(positions)+road_shift
    anchor_hit,anchor_ground=surface_hits(roads,anchors,up)
    # Check every half-metre, including an extra guard ray past the proposed pole position.
    distances=np.arange(.5,8.5,.5)
    points=anchors[:,None,None,:]+side[:,None,None,:]*np.array([-1,1])[None,:,None,None]*distances[None,None,:,None]
    hits,_=surface_hits(roads,points.reshape(-1,3),up)
    hits=hits.reshape(points.shape[:-1])
    candidates=[]
    for i,(index,key,lane) in enumerate(references):
        if not anchor_hit[i]:
            continue
        for j in range(2):
            for n in range(1,len(distances)-1):
                # Inside-road sample at n-1; two outside-road samples then a third guard.
                if n+2>=len(distances) or not hits[i,j,n-1] or hits[i,j,n:n+3].any():
                    continue
                point=points[i,j,n+1].copy()
                point+=up*float((anchor_ground[i]-point)@up)
                xy=horizontal(point)
                if np.any(xy<low) or np.any(xy>high):
                    break
                clearance=footprint_distance(xy,roof_edges)
                candidates.append(dict(id=f"{index:04d}-{key}-{j}",index=index,vehicle_id=key,road_id=lane["road_id"],
                                       side="right" if j else "left",ground=point.tolist(),
                                       road_anchor=anchor_ground[i].tolist(), height_m=height_m,
                                       antenna=(point+height_m*up).tolist(),
                                       center_distance_m=float(np.linalg.norm(xy-center)),
                                       building_clearance_m=clearance, status="pending"))
                break
    if candidates:
        intersects,_=surface_hits(roofs,[c["ground"] for c in candidates],up)
        for candidate,inside in zip(candidates,intersects,strict=True):
            candidate["status"]="ok" if not inside and candidate["building_clearance_m"]>=3.0 else "building_clearance"
    selected=dict(select_rsu(candidates))
    for name in ("ground","antenna","road_anchor"):
        selected[name+"_carla_road_equivalent"]=transform.inverse(np.asarray(selected[name])-road_shift).tolist()
    selected.update(strategy="experimental_sampled_roadside",center_local_xy_m=center.tolist(),
                    sampled_bounds_local_xy_m=[low.tolist(),high.tolist()],
                    road_surface_y_m=selected["road_anchor"][1],
                    ground_support="virtual at adjacent exported road height")
    return selected,candidates
