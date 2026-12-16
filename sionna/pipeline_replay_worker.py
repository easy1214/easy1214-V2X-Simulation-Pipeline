"""Existing geometry, channel and display primitives behind one offline worker."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict
from importlib.metadata import version
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from map_manifest import file_identity, write_manifest
from replay_statistics import compare_visual, number, read_csv


def pose_inputs(spec):
    from mobility_replay import require_file_hashes
    from replay_inputs import load_inputs

    current=spec.get("current_recording")
    if spec["config"]["mode"]=="simulate" and current is None:
        raise ValueError("A fresh simulation requires a current mobility verdict before channel processing")
    if current and any(spec["adapter"]["artifacts"][key]!=current[key] for key in ("frames","report")):
        raise ValueError("Resolved worker input differs from the accepted fresh recording")
    paths,identity,meta,transform,frames,observations=load_inputs(spec["adapter"])
    if identity!=spec["identity"] or len(spec["adapter"]["recording"]["seeds"])!=spec["vehicle_count"]:
        raise ValueError("Resolved inputs differ from the approved scenario")
    if any(issues for _,issues in observations):
        raise ValueError("Replay contains missing or invalid recorded vehicle poses")
    require_file_hashes(spec["identity_inputs"],file_identity)
    return paths,meta,transform,frames,observations


def cuda_modules():
    import drjit as dr
    import mitsuba as mi
    import sionna.rt as rt

    if version("sionna-rt")!="1.2.2" or not mi.variant().startswith("cuda"):
        raise RuntimeError(f"Expected Sionna RT 1.2.2 CUDA, found {version('sionna-rt')} / {mi.variant()}")
    return dr,mi,rt


def geometry(spec,root):
    _,mi,_=cuda_modules()
    from run_v2v_replay import geometry_audit
    from run_fleet_replay import export

    paths,meta,transform,frames,observations=pose_inputs(spec)
    actors=spec["adapter"]["recording"]["seeds"]
    limits=spec["adapter"]["geometry"]
    rows=geometry_audit(paths,meta,transform,frames,observations,limits,actors)
    out=root/"geometry"
    with (out/"geometry.csv").open("x",newline="") as stream:
        export(stream,tuple(dict.fromkeys(k for row in rows for k in row)),rows,header=True)
    by_vehicle={v:dict(Counter(r["status"] for r in rows if r["vehicle_id"]==v)) for v in actors}
    counts=dict(Counter(r["status"] for r in rows))
    passed=set(counts)<={"ok","missing_road_mesh"} and all(
        1-c.get("ok",0)/len(frames)<=limits["max_unvalidated_fraction"]+1e-12
        for c in by_vehicle.values())
    write_manifest(out/"validation.json",dict(passed=passed,frames=len(frames),vehicles=len(actors),
                   by_vehicle=by_vehicle,counts=counts,limits=limits,backend=mi.variant(),
                   suspect_poses=[dict(frame=r["frame"],vehicle_id=r["vehicle_id"],status=r["status"])
                                  for r in rows if r["status"]!="ok"]))
    if "current_recording" in spec and spec["stations"]:
        from rsu_geometry import audit_fixed_station

        height=spec["radio"]["rsu"]["height_m"]
        audits={key:audit_fixed_station(paths["scene"],transform,station,height)
                for key,station in spec["stations"].items()}
        write_manifest(out/"rsu_validation.json",dict(passed=all(a["passed"] for a in audits.values()),
                        stations=audits,identity=spec["identity"]))
    return int(not passed)


def endpoints_from_geometry(root, frames, stations):
    from communication_scenario import stationary_endpoint

    if not json.loads((root/"geometry/validation.json").read_text())["passed"]:
        raise ValueError("No accepted current trajectory geometry")
    fixed={k:stationary_endpoint(v["antenna"]) for k,v in stations.items()}
    endpoints={f["frame"]:dict(fixed) for f in frames}
    for r in read_csv(root/"geometry/geometry.csv"):
        key=r["vehicle_id"]
        frame=endpoints[int(r["frame"])]
        if key in frame:
            raise ValueError("Duplicate geometry endpoint")
        frame[key]=dict(status=r["status"],antenna=json.loads(r["antenna"]) if r["antenna"] else None)
    if any(len(values)!=len(stations)+len(frames[0]["vehicles"]) for values in endpoints.values()):
        raise ValueError("Incomplete trajectory geometry")
    return endpoints


def channels(spec,root):
    dr,mi,rt=cuda_modules()
    from channel_metrics import configure_siso_scene
    from communication_scenario import DirectedLink
    from fleet_channel import SceneSolver, evaluate_frame
    from mobility_replay import sample_indices
    from run_fleet_replay import CHANNEL_COLUMNS, FRAME_COLUMNS, export

    paths,meta,_,frames,_=pose_inputs(spec)
    radio=spec["radio"]
    links=tuple(DirectedLink(*p) for p in radio["links"])
    endpoints=endpoints_from_geometry(root,frames,spec["stations"])
    selected=sample_indices(len(frames),radio["rate_hz"])
    strategy="batch" if radio["kind"]=="v2i" and len({l.rx for l in links})==1 else "separate"
    started=time.perf_counter()
    scene=rt.load_scene(str(paths["scene"]),merge_shapes=False)
    configure_siso_scene(scene,rt,radio["frequency_hz"])
    dr.sync_thread()
    setup=time.perf_counter()-started
    solve=SceneSolver(scene,rt,dr.sync_thread,meta["em_polarization"]["orientation_rad"])
    counts=Counter()
    out=root/"channels"
    report=dict(stage="running",strategy=strategy,expected_rows=len(selected)*len(links),
                frequency_hz=radio["frequency_hz"],scene_frequency_hz=float(scene.frequency[0]),
                setup_s=setup,backend=mi.variant(),radio=radio,
                frames_sha256=spec["adapter"]["artifacts"]["frames"]["sha256"])
    write_manifest(out/"run.json",report)
    try:
        with ((out/"channel.csv").open("x",newline="") as channel_file,
              (out/"frame_timing.csv").open("x",newline="") as frame_file):
            export(channel_file,CHANNEL_COLUMNS,[],header=True)
            export(frame_file,FRAME_COLUMNS,[],header=True)
            for i in selected:
                frame=frames[i]
                rows,stats=evaluate_frame(frame,endpoints[frame["frame"]],links,solve,radio["solver"],strategy,
                                          frequency_hz=radio["frequency_hz"])
                for row in rows:
                    counts[row["status"]]+=1
                export(channel_file,CHANNEL_COLUMNS,rows)
                export(frame_file,FRAME_COLUMNS,[stats])
                if any(r["status"] in {"solver_error","geometry_error","zero_gain"} for r in rows):
                    report["stage"]="solver_failed"
                    return 2
        report["stage"]="completed"
        return 0
    finally:
        report.update(status_counts=dict(counts),seconds=time.perf_counter()-started)
        write_manifest(out/"run.json",report)


def display(spec,root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mitsuba as mi
    import numpy as np
    from communication_scenario import DirectedLink
    from link_visualization import Palette, build_states
    from plot_link_visualization import ComparisonMap
    from plot_v2v_replay import plot_trajectories
    from run_link_visualization import choose_cases, load_geometry, write_states

    if mi.variant() is None:
        mi.set_variant("scalar_rgb")
    paths,meta,transform,frames,observations=pose_inputs(spec)
    cfg=spec["config"]
    actor_ids=spec["adapter"]["recording"]["seeds"]
    r=spec["radio"]
    out=root/"visualization"
    stations=spec["stations"]
    links=tuple(DirectedLink(*link) for link in r["links"])
    low,high=cfg["outputs"]["visualization"]["thresholds_db"]
    palette=Palette(low,high)
    geometry_file=root/"geometry/geometry.csv"
    poses=load_geometry(geometry_file,frames,observations,actor_ids,transform,meta)
    name=cfg["mobility"]["configuration_id"]

    def states_for(channel_file, station_data, pose_data):
        rows=read_csv(channel_file)
        for row in rows:
            for field in ("frame","world_id"):
                row[field]=int(row[field])
            for field in ("elapsed_s","simulation_time_s"):
                row[field]=float(row[field])
        return list(build_states(name,frames,pose_data,station_data,links,rows,r["rate_hz"],palette))

    rows=states_for(root/"channels/channel.csv",stations,poses)
    write_states(out/"visualization.csv",rows)
    cases=choose_cases(rows,None)
    view=ComparisonMap(rows,stations,palette,paths["scene"],transform.export,r["rate_hz"],
                       frequency_hz=r["frequency_hz"])
    for label,models in cases.items():
        view.set_frame(models["sionna_rt"]["frame"])
        view.fig.savefig(out/f"{label}.png",dpi=135)
    plt.close(view.fig)
    write_manifest(out/"comparison_frames.json",cases)
    plot_trajectories(root/"geometry",root/"adapter.json",read_csv(geometry_file),
                      title=f"{name} · Antennen- und Fahrzeugtrajektorien",output=out/"trajektorien.png")
    raw=read_csv(root/"channels/channel.csv")
    fig,axes=plt.subplots(3,1,figsize=(12,9),layout="constrained",sharex=True)
    for link in links:
        series=[row for row in raw if row["link_id"]==link.id]
        t=[float(row["elapsed_s"]) for row in series]
        def y(key):
            return [np.nan if (n:=number(row[key])) is None else n for row in series]
        s,=axes[0].plot(t,y("pathloss_db"),label=link.id)
        axes[0].plot(t,y("fspl_db"),"--",color=s.get_color(),alpha=.6)
        axes[1].plot(t,y("delta_fspl_db"),color=s.get_color())
        axes[2].plot(t,y("rms_delay_spread_ns"),color=s.get_color())
    for ax,label in zip(axes,("Pfaddämpfung [dB]","Sionna − FSPL [dB]","RMS Delay Spread [ns]"),strict=True):
        ax.set_ylabel(label)
        ax.grid(alpha=.22)
    axes[0].legend(ncol=min(4,len(links)))
    axes[2].set_xlabel("Simulationszeit [s]")
    fig.suptitle(f"{name} · {r['frequency_hz']/1e9:g} GHz · FSPL gestrichelt")
    fig.savefig(out/"kanalvergleich.png",dpi=150)
    plt.close(fig)
    if spec["reference_profile"]:
        current=read_csv(out/"visualization.csv")
        if "reference_states" in spec["inputs"] and [low,high]==[85,100]:
            previous=read_csv(spec["inputs"]["reference_states"]["path"])
            basis="archived_wp8"
        else:
            old_poses=load_geometry(Path(spec["inputs"]["geometry"]["path"]),frames,observations,
                                    actor_ids,transform,meta)
            derived=states_for(spec["inputs"]["channels"]["path"],stations,old_poses)
            write_states(out/"derived_reference_states.csv",derived)
            previous=read_csv(out/"derived_reference_states.csv")
            basis="derived_from_archived_channels"
        comparison=compare_visual(current,previous,spec["tolerances"]["pathloss_db"])
        write_manifest(out/"reference_comparison.json",dict(comparison,basis=basis))
        if not comparison["passed"]:
            return 2
    write_manifest(out/"summary.json",dict(rows=len(rows),palette=asdict(palette),figures=len(cases)+2,
                  statuses={model:dict(Counter(row["status"] for row in rows if row["model"]==model))
                            for model in ("fspl","sionna_rt")}))
    return 0


def radio_map(spec,root):
    dr,mi,rt=cuda_modules()
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from channel_metrics import configure_siso_scene, FREQUENCY_HZ
    from radio_map_grid import combine, export_csv, free_space, reference_grid
    from run_radio_map import Experiment, compare_fields, geometry_masks

    paths,meta,_,_,_=pose_inputs(spec)
    if spec["radio"]["frequency_hz"]!=FREQUENCY_HZ or len(spec["stations"])!=1:
        raise ValueError("WP10 raster adapter requires the bound 5.9 GHz station")
    from mobility_replay import require_file_hashes
    map_inputs=json.loads((root/"radio_map/inputs.json").read_text())
    archive=require_file_hashes(map_inputs,file_identity)
    original=json.loads(archive["reference_run"].read_text())
    opts=spec["config"]["outputs"]["radio_map"]
    station,=spec["stations"].values()
    if original["stage"]!="completed" or original["identities"]!=spec["identity"] or station!=original["station"]:
        raise ValueError("WP10 scene or station is not identical to the replay")
    config=original["config"]
    # WP10 uses the nominal exported road offset; the mesh hit is float32.
    grid,expected=reference_grid(opts,original["grid"],meta["road_placement_sionna_m"][1])
    out=root/"radio_map"
    exp=Experiment(out,config,meta["em_polarization"]["orientation_rad"])
    scene=rt.load_scene(str(paths["scene"]),merge_shapes=False)
    configure_siso_scene(scene,rt)
    exp.transmitter(scene,station["antenna"])
    gain=np.zeros(grid.shape)
    passes=np.zeros(grid.shape,dtype=int)
    total=0
    for seed,n in zip(config["full_seeds"],config["full_ray_counts"],strict=True):
        value=exp.radio(scene,grid,f"full_seed_{seed}",n,seed)
        gain+=value*n
        passes+=value>0
        total+=n
    gain/=total
    if not np.isfinite(gain).all() or (gain<0).any():
        raise ValueError("Invalid raster power gain")
    road,roof=geometry_masks(paths["scene"],grid)
    status,loss=combine(gain,roof)
    distance,analytic_gain,analytic,valid=free_space(grid.centers(),station["antenna"])
    analytic_status=np.where(~valid,"invalid_distance",np.where(roof,"excluded","valid"))
    fields=dict(distance_m=distance,fspl_gain=analytic_gain,fspl_db=analytic,fspl_status=analytic_status,
                radio_gain=gain,sionna_db=loss,status=status,delta_db=loss-np.where(analytic_status=="valid",analytic,np.nan),
                road_hit=road,under_roof=roof,positive_passes=passes)
    # WP10's export contract includes both experimental attenuation classes.
    from link_visualization import Palette
    palette=Palette(*spec["config"]["outputs"]["visualization"]["thresholds_db"])
    fields["color_class"]=np.array([palette.classify("valid",x) if state=="positive" else
                                   "black" if state=="zero" else "gray" for state,x in
                                   zip(status.flat,loss.flat)]).reshape(grid.shape)
    fields["fspl_class"]=np.array([palette.classify(state,x) for state,x in
                                    zip(analytic_status.flat,analytic.flat)]).reshape(grid.shape)
    export_csv(out/"radio_map.csv",grid,fields)
    np.savez_compressed(out/"radio_map.npz",xyz_m=grid.centers(),**fields)
    comparison=None
    if grid==expected:
        with np.load(archive["reference_grid"],allow_pickle=False) as previous:
            if not np.array_equal(grid.centers(),previous["xyz_m"]):
                raise ValueError("WP10 grid centers differ")
            comparison=compare_fields(previous["radio_gain"],gain)
            comparison["status_matches"]=int((status==previous["status"]).sum())
            error=comparison["absolute_difference_db"].get("max",math.inf)
            comparison["passed"]=comparison["status_matches"]==gain.size and error<=.02
    write_manifest(out/"run.json",dict(stage="completed",grid=asdict(grid),station=station,identities=spec["identity"],
                   frequency_hz=FREQUENCY_HZ,backend=mi.variant(),rays=total,comparison=comparison,
                   status_counts=dict(Counter(status.flat)),source=map_inputs,palette=asdict(palette),
                   radio_solver=config["radio"],ray_lattices=list(zip(config["full_seeds"],config["full_ray_counts"]))))
    fig,axes=plt.subplots(1,2,figsize=(10,8),sharex=True,sharey=True,layout="constrained")
    for ax,label,data in zip(axes,("FSPL","Sionna RT"),(np.where(roof,np.nan,analytic),loss),strict=True):
        im=ax.imshow(data,origin="lower",extent=grid.bounds,vmin=65,vmax=130,cmap="viridis")
        ax.scatter(station["antenna"][0],-station["antenna"][2],marker="^",c="white",edgecolors="black")
        ax.set(title=label,xlabel="Lokales Ost [m]",ylabel="Lokales Nord [m]")
    fig.colorbar(im,ax=axes,label="Pfaddämpfung [dB]",shrink=.75)
    fig.savefig(out/"radio_map.png",dpi=130)
    plt.close(fig)
    return int(comparison is not None and not comparison["passed"])


def radio_graphics(spec,root):
    import numpy as np
    from plot_radio_map import render_spatial
    from replay_statistics import distribution

    paths,_,transform,_,_=pose_inputs(spec)
    out=root/"radio_map"
    run=json.loads((out/"run.json").read_text())
    with np.load(out/"radio_map.npz",allow_pickle=False) as archive:
        fields={key:archive[key] for key in archive.files}
    trajectories=[dict(vehicle=r["vehicle_id"],frame=int(r["frame"]),geometry_status=r["status"],
                       antenna=json.loads(r["antenna"]) if r["antenna"] else None)
                  for r in read_csv(root/"geometry/geometry.csv")]
    write_manifest(out/"trajectories.json",trajectories)
    render_spatial(out,run,fields,paths["scene"],transform,run["station"],
                   label=spec["config"]["mobility"]["configuration_id"])
    fspl=fields["fspl_db"][fields["fspl_status"]=="valid"]
    stats=dict(cells=int(fields["status"].size),by_status=run["status_counts"],
               cells_with_fspl=int(fspl.size),trajectory_poses=len(trajectories),
               distributions=dict(fspl_db=distribution(fspl.tolist()),
                  sionna_db=distribution(fields["sionna_db"][np.isfinite(fields["sionna_db"])].tolist()),
                  delta_db=distribution(fields["delta_db"][np.isfinite(fields["delta_db"])].tolist())),
               attenuation_classes=dict(Counter(fields["color_class"].flat)),
               comparison=run["comparison"],grid=run["grid"],scene=run["identities"],
               mode="planar_area_estimator",frames_sha256=spec["adapter"]["artifacts"]["frames"]["sha256"])
    write_manifest(out/"statistics.json",stats)
    return 0


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("geometry","channels","visualization","radio_map","radio_graphics"))
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    spec=json.loads((args.root/"resolved.json").read_text())
    sys.exit({"geometry":geometry,"channels":channels,"visualization":display,
              "radio_map":radio_map,"radio_graphics":radio_graphics}[args.phase](spec,args.root))
