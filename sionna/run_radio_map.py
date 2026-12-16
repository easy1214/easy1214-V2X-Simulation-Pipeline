"""Validate and run a bounded, scene-bound radio map on the installed GPU API."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict
from importlib.metadata import version
import json
import math
from pathlib import Path
import shutil
import time

import drjit as dr
import mitsuba as mi
import numpy as np
import sionna.rt as rt

from channel_metrics import FREQUENCY_HZ, configure_siso_scene, sionna_indirect_path_indices, sionna_link_metrics
from link_visualization import Palette
from mobility_replay import require_file_hashes
from radio_map_grid import Grid, aggregate, combine, export_csv, free_space, loss_db, validate_station_binding
from replay_inputs import load_inputs, read_json
from scene_geometry import load_meshes, map_triangles
from validate_coordinate_alignment import surface_hits
from run_fleet_replay import resource_sample
from map_manifest import file_identity, write_manifest


def load_archive(config):
    sources = require_file_hashes(config["sources"],file_identity)
    archive = read_json(sources["archive"])
    files,ids,meta,transform,frames,_ = load_inputs(archive)
    station = read_json(files[archive["scenario"]["stationary_artifacts"]["rsu1"]])
    pinned = read_json(sources["wp7"])
    validate_station_binding(station,pinned,ids,meta["em_polarization"])
    if (not np.allclose(meta["road_placement_sionna_m"],[0,.30,0],atol=1e-6,rtol=0)
            or archive["recording"]["scenario_id"]!="F1"):
        raise ValueError("Incompatible road height or mobility domain")
    basis = transform.export.basis
    if not np.allclose(basis,[[1,0,0],[0,0,1],[0,-1,0]],atol=1e-12,rtol=0) or (
            transform.export.scale!=1 or any(transform.export.translation)):
        raise ValueError("Planar raster requires the validated east/up/minus-north basis")
    return sources,archive,files,ids,meta,transform,frames,station


def distribution(a):
    values = np.asarray(a)
    values = values[np.isfinite(values)]
    return dict(zip(("min","p05","median","p95","max"),map(float,np.quantile(values,[0,.05,.5,.95,1])))) if values.size else {}


def compare_fields(left,right):
    a,b = left>0,right>0
    return dict(cells=left.size,left_positive=int(a.sum()),right_positive=int(b.sum()),
                positive_mask_agreement=int((a==b).sum()),
                both_positive=int((a&b).sum()),difference_db=distribution((loss_db(right)-loss_db(left))[a&b]),
                absolute_difference_db=distribution(abs(loss_db(right)-loss_db(left))[a&b]))


class Experiment:
    def __init__(self,out,config,orientation):
        self.out = out
        self.config = config
        self.orientation = orientation
        self.started = time.monotonic()
        self.solver = rt.RadioMapSolver()
        self.point_solver = rt.PathSolver()
        self.telemetry = []

    def budget(self):
        r = resource_sample()
        r["disk_free_bytes"] = shutil.disk_usage(self.out).free
        if (time.monotonic()-self.started>self.config["wall_budget_s"]
                or r["host_available_kib"]<8*1024**2 or r["disk_free_bytes"]<1024**3
                or r["process_gpu_mib"] is None or r["process_gpu_mib"]>self.config["gpu_budget_mib"]):
            raise RuntimeError(f"Radio-map resource budget exceeded or unavailable: {r}")
        return r

    def radio(self,scene,grid,name,samples,seed,**overrides):
        before = self.budget()
        settings = dict(self.config["radio"],samples_per_tx=samples,seed=seed)|overrides
        start = time.monotonic()
        result = self.solver(scene,**grid.arguments,**settings)
        dr.sync_thread()
        centers = np.asarray(result.cell_centers)
        gain = grid.check_solver_tensors(centers,np.asarray(result.path_gain)).astype(float)
        elapsed = time.monotonic()-start
        self.telemetry.append(dict(name=name,seconds=elapsed,grid=asdict(grid),settings=settings,
                                   shape=list(gain.shape),resources_before=before,resources_after=self.budget()))
        np.save(self.out/f"{name}.npy",gain,allow_pickle=False)
        write_manifest(self.out/"telemetry.json",self.telemetry)
        return gain

    def transmitter(self,scene,position):
        tx = rt.Transmitter(name="source",position=position,orientation=self.orientation)
        scene.add(tx)
        return tx

    def point(self,scene,tx,rx,source,target,settings):
        tx.position = list(map(float,source))
        rx.position = list(map(float,target))
        paths = self.point_solver(scene,**settings)
        dr.sync_thread()
        result = sionna_link_metrics(paths)
        indirect = len(sionna_indirect_path_indices(paths,result))
        return dict(pathloss_db=result.pathloss_db,num_paths=result.num_paths,status=result.status,
                    direct=result.num_paths>indirect)


def free_control(experiment,point_settings):
    grid = Grid((-25.,35.,-10.,30.),5.,2.)
    source = (2.,14.,-3.)
    scene = rt.load_scene()
    configure_siso_scene(scene,rt)
    tx = experiment.transmitter(scene,source)
    specs = [("free_5m",grid,1048576,42),("free_5m_repeat",grid,1048576,73),
             ("free_5m_alt_lattice",grid,1310720,42),
             ("free_2m",Grid(grid.bounds,2.,2.),2097152,42)]
    result = {}
    first_map = None
    tolerance = experiment.config["free_tolerance"]
    passed = True
    for name,g,samples,seed in specs:
        gain = experiment.radio(scene,g,name,samples,seed,max_depth=0,specular_reflection=False)
        if first_map is None:
            first_map = loss_db(gain)
        _,_,fspl,_ = free_space(g.centers(),source)
        error = loss_db(gain)-fspl
        max_error = float(np.nanmax(abs(error)))
        result[name] = dict(cells=gain.size,positive=int((gain>0).sum()),max_absolute_db=max_error,
                            error_db=distribution(error))
        passed &= max_error<=tolerance["cell_db"][name] and (gain>0).all()
    rx = rt.Receiver(name="probe",position=(0,2,0),orientation=experiment.orientation)
    scene.add(rx)
    probes = []
    for i,j in [(0,0),(2,5),(4,7),(7,11)]:
        center = grid.centers()[i,j]
        d,_,fspl,_ = free_space(center,source)
        ray = experiment.point(scene,tx,rx,source,center,dict(point_settings,max_depth=0,specular_reflection=False))
        passed &= ray["direct"] and abs(ray["pathloss_db"]-fspl)<=tolerance["point_db"]
        probes.append(dict(row=i,col=j,world_m=center.tolist(),distance_m=float(d),fspl_db=float(fspl),
                           radio_map_db=float(first_map[i,j]),**ray))
    result.update(passed=bool(passed),points=probes,tolerance=tolerance)
    write_manifest(experiment.out/"free_control.json",result)
    if not passed:
        raise RuntimeError("Free-space validation gate failed")


def geometry_masks(path,grid):
    mesh = load_meshes(path)
    points = grid.centers().reshape(-1,3)
    results = {}
    for key,pattern in (("road","_roads_"),("roof","buildings-roof")):
        subset = {name:value for name,value in mesh.items() if pattern in name}
        if not subset:
            raise ValueError(f"No {key} mesh for geometry mask")
        scene = mi.load_dict({"type":"scene",**subset})
        hit,position = surface_hits(scene,points,np.array([0,1,0]))
        if key=="roof":
            hit &= position[:,1]>points[:,1]+.05
        results[key] = hit.reshape(grid.shape)
    return results["road"],results["roof"]


def select_probes(grid,results,count=8):
    """Select eight deterministic cell centers across gain, geometry and distance strata."""
    status,distance,footprint,road,loss = (results[k] for k in ("status","distance_m","under_roof","road_hit","sionna_db"))
    adjacent = np.zeros(grid.shape,dtype=bool)
    adjacent[1:] |= footprint[:-1]
    adjacent[:-1] |= footprint[1:]
    adjacent[:,1:] |= footprint[:,:-1]
    adjacent[:,:-1] |= footprint[:,1:]
    chosen = {}
    for name,mask,rank,q in (
        ("near",(status=="positive")&road,distance,0.),
        ("far",status=="positive",distance,1.),
        ("road_middle",(status=="positive")&road,distance,.5),
        ("building_edge",(status=="positive")&adjacent,distance,.5),
        ("weak",status=="positive",loss,.95),
        ("zero_near",status=="zero",distance,0.),
        ("zero_middle",status=="zero",distance,.5),
        ("open_middle",(status=="positive")&~adjacent,distance,.5),
    ):
        candidates = sorted((tuple(map(int,ij)) for ij in np.argwhere(mask) if tuple(ij) not in chosen),
                            key=lambda ij:(rank[ij],ij))
        if candidates:
            chosen[candidates[round(q*(len(candidates)-1))]] = name
    return list(chosen.items())[:count]


def point_probes(experiment,scene,tx,source,grid,fields,settings):
    rx = rt.Receiver(name="probe",position=(0,2,0),orientation=experiment.orientation)
    scene.add(rx)
    points = select_probes(grid,fields)
    write_manifest(experiment.out/"point_plan.json",[dict(row=i,column=j,stratum=reason)
                                                     for (i,j),reason in points])
    rows = []
    centers = grid.centers()
    for (i,j),reason in points:
        p = centers[i,j].tolist()
        base = dict(row=i,column=j,stratum=reason,xyz_m=p,distance_m=fields["distance_m"][i,j],
                    fspl_db=float(fields["fspl_db"][i,j]),map_status=fields["status"][i,j],
                    map_db=None if not np.isfinite(fields["sionna_db"][i,j]) else float(fields["sionna_db"][i,j]))
        for direction,a,b in (("rsu_to_point",source,p),("point_to_rsu",p,source)):
            rows.append(dict(base,direction=direction,**experiment.point(scene,tx,rx,a,b,settings)))
    write_manifest(experiment.out/"point_comparison.json",rows)


def trajectories(sources,grid,fields,out):
    with sources["wp7_geometry"].open() as stream:
        geometry = list(csv.DictReader(stream))
    with sources["wp7_channels"].open() as stream:
        channel = {(int(r["frame"]),r["tx_id"]):r for r in csv.DictReader(stream)}
    projected, pairs = [], []
    first_frame = min(frame for frame,_ in channel)
    centers = grid.centers()
    for r in geometry:
        p = json.loads(r["antenna"]) if r["antenna"] else None
        k = (int(r["frame"]),r["vehicle_id"])
        projected.append(dict(frame=k[0],vehicle=k[1],antenna=p,geometry_status=r["status"]))
        if k not in channel or (k[0]-first_frame)%40:
            continue
        row = channel[k]
        ij = grid.locate(p[0],-p[2]) if p and r["status"]=="ok" else None
        map_db = fields["sionna_db"][ij] if ij is not None else np.nan
        pairs.append(dict(frame=k[0],vehicle=k[1],antenna=p,cell=ij,
                          height_difference_m=None if p is None else p[1]-grid.height_m,
                          offset_from_cell_center_m=None if ij is None else math.hypot(
                            p[0]-centers[ij][0],p[2]-centers[ij][2]),
                          map_status=fields["status"][ij] if ij is not None else "outside_or_invalid",
                          map_db=float(map_db) if np.isfinite(map_db) else None,
                          wp7_status=row["status"],wp7_pathloss_db=float(row["pathloss_db"]) if row["pathloss_db"] else None))
    write_manifest(out/"trajectory_comparison.json",pairs)
    write_manifest(out/"trajectories.json",projected)


def execute(config,out):
    out.mkdir(parents=True,exist_ok=False)
    sources,archive,files,ids,meta,transform,frames,station = load_archive(config)
    if version("sionna-rt")!="1.2.2" or not mi.variant().startswith("cuda"):
        raise RuntimeError("Expected the validated Sionna RT 1.2.2 CUDA environment")
    antenna = meta["em_polarization"]
    experiment = Experiment(out,config,antenna["orientation_rad"])
    report = dict(stage="control",config=config,identities=ids,scene_identity=meta["scene_identity"],
                  station=station,frequency_hz=FREQUENCY_HZ,antenna=antenna,backend=mi.variant(),
                  versions={k:version(k) for k in ("sionna-rt","mitsuba","drjit")})
    write_manifest(out/"run.json",report)
    try:
        free_control(experiment,archive["solver"])
        start = time.monotonic()
        world = rt.load_scene(str(files["scene"]),merge_shapes=False)
        configure_siso_scene(world,rt)
        tx = experiment.transmitter(world,station["antenna"])
        dr.sync_thread()
        report.update(stage="probe",scene_initialization_s=time.monotonic()-start,
                      scene_frequency_hz=float(world.frequency[0]))
        full = Grid(tuple(config["bounds"]),5.,2.)
        patch = Grid(tuple(config["patch"]),5.,2.)
        for _,layer in map_triangles(files["scene"],transform.export):
            eps = 1e-5
            w,e,s,n = full.bounds
            if (layer[:,:,0].min()<w-eps or layer[:,:,0].max()>e+eps or
                    layer[:,:,1].min()<s-eps or layer[:,:,1].max()>n+eps):
                raise ValueError("Configured reference bounds exclude exported road or roof geometry")
        coarse = experiment.radio(world,patch,"probe_5m",config["probe_samples"],42)
        repeat = experiment.radio(world,patch,"probe_5m_repeat",config["probe_samples"],42)
        higher = experiment.radio(world,patch,"probe_5m_high",config["full_samples"],42)
        fine = experiment.radio(world,Grid(patch.bounds,2.,2.),"probe_2m_high",config["full_samples"],42)
        report["probe"] = dict(repeat=compare_fields(coarse,repeat),samples=compare_fields(coarse,higher),
                                resolution=compare_fields(aggregate(higher,5,10),aggregate(fine,2,10)),
                                finest_cell_positive=int((fine>0).sum()),finest_cells=fine.size)
        repeat_stats = report["probe"]["repeat"]
        if (any(not np.isfinite(a).all() or (a<0).any() for a in (coarse,repeat,higher,fine))
                or not (higher>0).any() or repeat_stats["positive_mask_agreement"]!=coarse.size
                or repeat_stats["absolute_difference_db"].get("max",math.inf)>.01):
            raise RuntimeError("Urban probe failed finite-gain or same-seed repeat gate")
        report["stage"]="full"
        write_manifest(out/"run.json",report)
        gains = np.zeros(full.shape)
        hit_passes = np.zeros(full.shape,dtype=int)
        total_samples = 0
        for k,(seed,samples) in enumerate(zip(config["full_seeds"],config["full_ray_counts"],strict=True),1):
            values = experiment.radio(world,full,f"full_seed_{seed}",samples,seed)
            gains += values*samples
            total_samples += samples
            hit_passes += values>0
            np.savez_compressed(out/"checkpoint.npz",mean_gain=gains/total_samples,positive_passes=hit_passes,pass_count=k)
        gains /= total_samples
        road,roof = geometry_masks(files["scene"],full)
        status,db = combine(gains,roof)
        distance,fspl_gain,fspl,valid = free_space(full.centers(),station["antenna"])
        analytical_status = np.where(~valid,"invalid_distance",np.where(roof,"excluded","valid"))
        delta = db-np.where(analytical_status=="valid",fspl,np.nan)
        palette = Palette()
        colors = np.array([palette.classify("valid",x) if state=="positive" else
                           "black" if state=="zero" else "gray" for state,x in zip(status.ravel(),db.ravel())]).reshape(full.shape)
        fspl_colors = np.array([palette.classify("valid" if state=="valid" else state,x)
                                for state,x in zip(analytical_status.ravel(),fspl.ravel())]).reshape(full.shape)
        fields = dict(distance_m=distance,fspl_gain=fspl_gain,fspl_db=fspl,fspl_status=analytical_status,
                      radio_gain=gains,sionna_db=db,status=status,delta_db=delta,road_hit=road,under_roof=roof,
                      positive_passes=hit_passes,color_class=colors,fspl_class=fspl_colors)
        export_csv(out/"radio_map.csv",full,fields)
        np.savez_compressed(out/"radio_map.npz",xyz_m=full.centers(),**fields)
        point_probes(experiment,world,tx,station["antenna"],full,fields,archive["solver"])
        trajectories(sources,full,fields,out)
        report.update(stage="completed",grid=asdict(full),palette=asdict(palette),cells=int(gains.size),total_samples=total_samples,
                      status_counts=dict(Counter(status.ravel())),color_counts=dict(Counter(colors.ravel())),
                      fspl_color_counts=dict(Counter(fspl_colors.ravel())),positive_road=int(((status=="positive")&road).sum()),
                      road_cells=int(road.sum()),sionna_db=distribution(db),fspl_db=distribution(fspl[~roof]),
                      delta_db=distribution(delta),wall_s=time.monotonic()-experiment.started)
    except Exception as error:
        report.update(error=str(error))
        raise
    finally:
        write_manifest(out/"run.json",report)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    execute(read_json(args.config),args.output)
