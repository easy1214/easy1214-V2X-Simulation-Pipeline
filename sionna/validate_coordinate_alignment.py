"""WP4 experiment. Read archived map/poses and the instrumented scene export."""

import argparse
import csv
import json
import math
from pathlib import Path
import re
import resource
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import drjit as dr
import mitsuba as mi
import numpy as np
import sionna.rt as rt

from channel_metrics import C_M_S, antenna_distance, configure_siso_scene, free_space_pathloss_db, sionna_link_metrics
from coordinate_transform import ProjectedMapTransform, Similarity, antenna_center, proper_orientation
from scene_geometry import load_meshes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from map_manifest import file_identity, scene_identity


def read_json(path):
    return json.loads(path.read_text())


def put_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stats(values):
    values = np.asarray(values)
    magnitudes = np.linalg.norm(values, axis=-1)
    return dict(count=len(values), mean_m=float(np.mean(magnitudes)),
                rmse_m=float(np.sqrt(np.mean(magnitudes**2))), max_m=float(np.max(magnitudes)))


def projected_manifest(xodr, osm, scene, audit, net, run):
    header = ET.parse(xodr).getroot().find("header")
    location = net.find("location")
    source_proj = header.findtext("geoReference").split()
    if source_proj != location.get("projParameter").split() or "+proj=utm" not in source_proj:
        raise ValueError("Expected identical SUMO net/XODR UTM parameters")
    offset = header.find("offset")
    origin = [float(offset.get(axis)) for axis in "xyz"]
    if float(offset.get("hdg")) != 0 or origin[2] != 0:
        raise ValueError("This audit only establishes the unrotated flat SUMO export")
    if not np.allclose(origin[:2], -np.array(location.get("netOffset").split(","), dtype=float), atol=1e-8, rtol=0):
        raise ValueError("The XODR and SUMO offsets differ")
    projection = audit["projection"]
    if projection["type"] != "TransverseMercator" or projection["k"] != 1:
        raise ValueError("Expected the audited Blosm spherical TM")
    axis = np.asarray(audit["export_axis_matrix"])
    if axis.shape != (4, 4) or not np.array_equal(axis[-1], [0,0,0,1]):
        raise ValueError("Unexpected export axis matrix")
    return dict(schema_version=1,
                identities=dict(osm=file_identity(osm)["sha256"], xodr=file_identity(xodr)["sha256"],
                                scene=scene_identity(scene, run)["sha256"]),
                source_frame=dict(basis=np.diag([1,-1,1]).tolist(), translation=origin, scale=1),
                export_frame=dict(basis=axis[:3,:3].tolist(), translation=axis[:3,3].tolist(), scale=1),
                proj_pipeline=["+proj=pipeline", "+step", "+inv", *source_proj, "+step", "+proj=tmerc",
                               f"+lat_0={projection['lat']}", f"+lon_0={projection['lon']}",
                               f"+R={projection['radius']}", "+k=1"],
                source_projection=source_proj, blosm_projection=projection,
                height_reference="shared model ground zero, no geodetic vertical datum",
                scope="experimental, not integrated in the production pipeline")


def surface_hits(scene, xyz, up):
    # Rays are cast along physical down, not the numerical Z axis of the export.
    origin = np.asarray(xyz) + 60 * up
    ray = mi.Ray3f(mi.Point3f(*(mi.Float(axis) for axis in origin.T)),
                  mi.Vector3f(*map(float, -up)))
    hit = scene.ray_intersect(ray)
    return np.asarray(hit.is_valid()), np.asarray(hit.p).T


def carla_waypoint_residuals(xodr_root, rows):
    roads = {int(r.get("id")):r for r in xodr_root.findall("road")}
    result = []
    for row in rows:
        road = roads[row["road"]]
        station = row["s"]
        lanes = road.find("lanes")
        sections = [v for v in lanes.findall("laneSection") if float(v.get("s")) <= station]
        offsets = [v for v in lanes.findall("laneOffset") if float(v.get("s")) <= station]
        geometries = [v for v in road.findall("planView/geometry") if float(v.get("s")) <= station]
        if not (sections and geometries) or geometries[-1].find("line") is None:
            continue
        def polynomial(item, x):
            return sum(float(item.get(k, 0))*x**i for i,k in enumerate("abcd"))
        off = polynomial(offsets[-1],station-float(offsets[-1].get("s"))) if offsets else 0
        section = sections[-1]
        local_s = station-float(section.get("s"))
        lane_id = row["lane"]
        sign = 1 if lane_id > 0 else -1
        widths = []
        for i in range(1, abs(lane_id)+1):
            lane = section.find(f"*/lane[@id='{i*sign}']")
            if lane is None:
                break
            width = [v for v in lane.findall("width") if float(v.get("sOffset")) <= local_s]
            if not width:
                break
            widths.append(polynomial(width[-1], local_s-float(width[-1].get("sOffset"))))
        if len(widths) != abs(lane_id):
            continue
        offset = off + sign*(sum(widths[:-1])+widths[-1]/2)
        geom = geometries[-1]
        hdg = float(geom.get("hdg"))
        d = station-float(geom.get("s"))
        xy = [float(geom.get("x"))+math.cos(hdg)*d-math.sin(hdg)*offset,
              float(geom.get("y"))+math.sin(hdg)*d+math.cos(hdg)*offset]
        expected = [xy[0], -xy[1], 0]
        result.append(dict(**row, expected=expected, error_m=float(np.linalg.norm(np.array(row["xyz"])-expected))))
    return result


def mobility_samples(trials, transform, offset, road_shift, identity):
    rows = []
    for path in trials:
        profile = read_json(path.parent.parent/"validation.json")["report"]
        if profile["xodr_sha256"] != identity:
            raise ValueError("A captured trajectory belongs to a different XODR")
        picks = {100, 400, 700, 1000}
        with path.open() as stream:
            for index, line in enumerate(stream):
                if index not in picks:
                    continue
                frame = json.loads(line)
                for vehicle in frame["vehicles"]:
                    if not vehicle["valid"]:
                        raise ValueError("Selected frame has invalid pose")
                    pos = vehicle["position"]
                    orientation = vehicle["orientation_deg"]
                    antenna = antenna_center(pos, orientation, offset)
                    point, mapped = transform.forward([pos, antenna]) + road_shift
                    waypoint = vehicle["exact_driving"] or vehicle["reference_waypoint"]
                    rows.append(dict(case=path.parents[2].name, frame=frame["frame"], elapsed_s=frame["elapsed_s"],
                                     vehicle_id=vehicle["vehicle_id"], carla=pos, antenna_carla=antenna.tolist(),
                                     orientation_carla_deg=orientation,
                                     sionna=point.tolist(), antenna_sionna=mapped.tolist(),
                                     road_id=waypoint["road_id"] if waypoint else None,
                                     lane_id=waypoint["lane_id"] if waypoint else None))
    return rows


def controlled_los(transform, offset, road_shift, limits):
    # Two equal pitches/rolls, distinct headings and off-axis surveyed virtual offsets.
    # Rotate the electromagnetic vertical to the scene's measured +Y independently.
    tx_antenna = antenna_center([700,-400,0], [8,25,-5], offset)
    rx_antenna = antenna_center([720,-380,0], [8,-65,-5], offset)
    tx, rx = transform.forward([tx_antenna, rx_antenna]) + road_shift
    distance = antenna_distance(tx, rx)
    scene = rt.load_scene()
    configure_siso_scene(scene, rt)
    vertical_to_y = [0, 0, -math.pi/2]
    scene.add(rt.Transmitter(name="tx", position=tx.tolist(), orientation=vertical_to_y))
    scene.add(rt.Receiver(name="rx", position=rx.tolist(), orientation=vertical_to_y))
    start = time.perf_counter()
    paths = rt.PathSolver()(scene=scene, max_depth=1, samples_per_src=128, los=True,
                            specular_reflection=False, diffuse_reflection=False, refraction=False,
                            diffraction=False, seed=42)
    dr.sync_thread()
    metrics = sionna_link_metrics(paths)
    if metrics.num_paths != 1 or metrics.status != "ok":
        raise RuntimeError("The controlled scene did not yield one valid LOS path")
    delay = metrics.earliest_delay_s*1e9
    error_ns = delay-distance/C_M_S*1e9
    loss_error = metrics.pathloss_db-free_space_pathloss_db(distance)
    return dict(tx_antenna_carla=tx_antenna.tolist(), rx_antenna_carla=rx_antenna.tolist(),
                tx=tx.tolist(), rx=rx.tolist(), carla_antenna_distance_m=antenna_distance(tx_antenna,rx_antenna),
                scene_distance_m=distance, sionna_delay_ns=delay, expected_delay_ns=distance/C_M_S*1e9,
                delay_error_ns=error_ns, pathloss_db=metrics.pathloss_db, fspl_error_db=loss_error,
                pass_check=abs(error_ns)<=limits["control_los_delay_ns"] and abs(loss_error)<=limits["control_fspl_db"],
                solver_seconds=time.perf_counter()-start)


def main(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    start = time.perf_counter()
    output = args.output or args.experiment
    if args.output:
        output.mkdir(parents=True, exist_ok=False)
    run = args.experiment/"run"
    scene_file = run/"sionna_scene/osm_sionna_scene.xml"
    audit = read_json(scene_file.with_name("blender_audit.json"))
    limits = read_json(args.experiment/"thresholds.json")
    net = ET.parse(run/"sumo.net.xml").getroot()
    xodr = ET.parse(args.xodr).getroot()
    carla_data = read_json(args.experiment/"carla_static.json")
    metadata = projected_manifest(args.xodr, run/"map.osm", scene_file, audit, net, run)
    transform = ProjectedMapTransform.from_manifest(metadata, osm_sha256=metadata["identities"]["osm"],
                                                      xodr_sha256=metadata["identities"]["xodr"],
                                                      scene_sha256=metadata["identities"]["scene"])
    if not mi.variant().startswith("cuda"):
        raise RuntimeError(f"Expected CUDA backend, got {mi.variant()}")
    rt_scene = rt.load_scene(str(scene_file), merge_shapes=False)
    meshes = load_meshes(scene_file)
    road_scene = mi.load_dict({"type":"scene", **{k:v for k,v in meshes.items() if "_roads_" in k}})
    up = transform.export.direction(None, [0,0,1])
    road_levels = [obj["matrix_world"][2][3] for obj in audit["objects"] if "_roads_" in obj["name"]]
    if not road_levels or not np.allclose(road_levels, road_levels[0], atol=1e-6, rtol=0):
        raise ValueError("Blosm road layers do not establish a common placement offset")
    road_level = road_levels[0]
    road_shift = up * road_level
    ids = {j.get("name") for j in xodr.findall("junction")}
    junctions = sorted((j for j in net.findall("junction") if j.get("id") in ids & audit["nodes"].keys()),
                       key=lambda j:j.get("id"))
    native = np.array([[float(j.get("x")), -float(j.get("y")), 0] for j in junctions])
    expected = transform.export.forward([audit["nodes"][j.get("id")][2:] for j in junctions])
    transformed = transform.forward(native)
    residuals = transformed-expected
    hit, ground = surface_hits(road_scene, expected, up)
    full_hit, full_ground = surface_hits(rt_scene.mi_scene, expected, up)
    landmarks = []
    for i, j in enumerate(junctions):
        lat,lon,*_ = audit["nodes"][j.get("id")]
        delta = residuals[i]
        landmarks.append(dict(osm_node=j.get("id"), lat=lat, lon=lon,
                              carla_x= native[i,0], carla_y=native[i,1], carla_z=native[i,2],
                              sionna_ref_x=expected[i,0], sionna_ref_y=expected[i,1], sionna_ref_z=expected[i,2],
                              transformed_x=transformed[i,0], transformed_y=transformed[i,1], transformed_z=transformed[i,2],
                              dx=delta[0],dy=delta[1],dz=delta[2], residual_m=np.linalg.norm(delta),
                              road_x=float(ground[i,0]) if hit[i] else None,
                              road_y=float(ground[i,1]) if hit[i] else None,
                              road_z=float(ground[i,2]) if hit[i] else None,
                              road_mesh_hit=bool(hit[i]), road_mesh_height_m=float(ground[i]@up) if hit[i] else None,
                              scene_hit=bool(full_hit[i]), first_scene_hit_height_m=float(full_ground[i]@up) if full_hit[i] else None))
    write_csv(output/"landmarks.csv", landmarks)
    # Demonstrate what an origin-only match or a global rigid fit would hide.
    src = native[:, :2]*[1,-1]
    dst = transform.export.inverse(expected)[:,:2]
    indices = np.arange(len(src))
    train, test = indices[::3], indices[indices%3 != 0]
    a, b = src[train],dst[train]
    u, _, vt = np.linalg.svd((a-a.mean(0)).T @ (b-b.mean(0)))
    rotation = u@vt
    rigid = (src[test]-a.mean(0))@rotation+b.mean(0)
    rigid_error = stats(rigid-dst[test])
    wp = carla_waypoint_residuals(xodr, carla_data["first_waypoints"])
    offline = carla_waypoint_residuals(xodr, read_json(args.experiment/"carla_offline_waypoints.json"))
    put_json(output/"native_waypoints.json", {"server":wp,"offline":offline})
    offset = np.asarray(carla_data["center"],dtype=float)
    offset[2] += carla_data["extent"][2]+.10
    poses = mobility_samples(args.frames, transform, offset, road_shift, metadata["identities"]["xodr"])
    pos = np.array([p["sionna"] for p in poses])
    inside, surf = surface_hits(road_scene,pos,up)
    inside_full, surf_full = surface_hits(rt_scene.mi_scene,pos,up)
    for i,row in enumerate(poses):
        row["road_mesh_hit"] = bool(inside[i])
        row["road_height_m"] = float(surf[i]@up) if inside[i] else None
        row["antenna_height_above_first_scene_hit_m"] = (
            float((np.asarray(row["antenna_sionna"])-surf_full[i])@up) if inside_full[i] else None)
    write_csv(output/"mobility_overlay.csv", poses)
    frames = proper_orientation(transform, [p["carla"] for p in poses],
                                [p["orientation_carla_deg"] for p in poses])
    put_json(output/"mobility_orientation.json", [
        {"case":p["case"], "frame":p["frame"], "vehicle_id":p["vehicle_id"],
         "vehicle_basis_forward_second_up":basis.tolist(),
         "virtual_em_orientation_rad":[0,0,-math.pi/2]}
        for p,basis in zip(poses,frames,strict=True)])
    fig,ax = plt.subplots(figsize=(11,9),layout="constrained")
    for name,mesh in meshes.items():
        if "_roads_" not in name and "buildings-roof" not in name:
            continue
        params = mi.traverse(mesh)
        vertices = np.asarray(params["vertex_positions"]).reshape(-1,3)
        xy = transform.export.inverse(vertices)[:,:2]
        faces = np.asarray(params["faces"]).reshape(-1,3)
        color = "#c8cfda" if "_roads_" in name else "#6c7888"
        ax.add_collection(PolyCollection(xy[faces],facecolors=color,edgecolors="none",alpha=.85))
    for case in sorted({p["case"] for p in poses}):
        pts = [p["sionna"] for p in poses if p["case"]==case]
        xy = transform.export.inverse(pts)[:,:2]
        ax.scatter(*xy.T,label=case,s=25)
    ref = transform.export.inverse(expected)[:,:2]
    ax.scatter(*ref.T,marker="+",c="#d45d00",s=13,label="OSM-/SUMO-Knoten")
    ax.autoscale()
    ax.set(aspect="equal",xlabel="Lokales Ost [m]",ylabel="Lokales Nord [m]",
           title="Juni-Szene · Mitsuba-Straßen und Gebäudedächer mit CARLA-Stichproben")
    ax.legend(loc="best")
    fig.savefig(output/"overlay.png",dpi=160)
    orientation = proper_orientation(transform,[700,-400,0],[8,25,-5])
    summary = dict(landmark_error=stats(residuals), rigid_holdout_error=rigid_error,
                   noncollinear=int(np.linalg.matrix_rank(native[:,:2]-native[:,:2].mean(0)))==2,
                   road_hit_landmarks=int(sum(hit)), full_hit_landmarks=int(sum(full_hit)),
                   road_heights_m=sorted(set(round(float(v),5) for v in ground[hit]@up)),
                   native_waypoint_error_m=max((row["error_m"] for row in wp),default=None),
                   native_waypoint_count=len(wp), offline_waypoint_count=len(offline),
                   offline_waypoint_max_m=max((row["error_m"] for row in offline),default=None), mobility_poses=len(poses), mobility_road_hits=int(sum(inside)),
                   scene_bounds=str(rt_scene.mi_scene.bbox()), offset=offset.tolist(),
                   road_layer_shift_sionna_m=road_shift.tolist(),
                   road_height_residual=stats(((ground[hit]@up)-road_level)[:,None]),
                   max_road_height_mismatch_without_placement_m=float(np.max(np.abs(ground[hit]@up))),
                   sampled_pose_road_height_residual=stats(((surf[inside]@up)-road_level)[:,None]),
                   orientation_example=orientation.tolist(), los=controlled_los(transform,offset,road_shift,limits),
                   projection_version=subprocess.run(["proj"],capture_output=True,text=True).stderr.splitlines()[0],
                   elapsed_s=time.perf_counter()-start, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    summary["checks"] = {
        "projected_landmarks": summary["noncollinear"] and len(landmarks)>=limits["minimum_noncollinear_landmarks"]
            and summary["landmark_error"]["max_m"] <= limits["projected_landmark_xy_m"],
        "native_line_to_carla": bool(wp) and summary["native_waypoint_error_m"] <= limits["native_xodr_to_carla_m"],
        "road_surface_placement": summary["road_height_residual"]["max_m"] <= limits["surface_height_m"]
            and all(inside) and summary["sampled_pose_road_height_residual"]["max_m"] <= limits["surface_height_m"],
        "controlled_los": summary["los"]["pass_check"],
    }
    metadata["scene_identity"] = scene_identity(scene_file,run)
    metadata["virtual_antenna_local_m"] = offset.tolist()
    metadata["road_placement_sionna_m"] = road_shift.tolist()
    metadata["road_placement_source"] = "Blosm wayZ layer; verified against road mesh hits"
    metadata["em_polarization"] = {"pattern":"iso", "polarization":"V", "orientation_rad":[0,0,-math.pi/2]}
    put_json(output/"transform_candidate.json",metadata)
    put_json(output/"validation.json",summary)
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment",type=Path)
    parser.add_argument("xodr",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--frames",nargs="+",type=Path,required=True)
    main(parser.parse_args())
