"""Plot WP5 recorded outputs without running the channel solver."""

import argparse
from collections import Counter
import csv
from itertools import groupby
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np

import mitsuba as mi

from coordinate_transform import Similarity
from scene_geometry import map_triangles


def csv_rows(file):
    with file.open() as stream:
        return list(csv.DictReader(stream))


def stats(rows, keys):
    result = {}
    for key in keys:
        values = [float(row[key]) for row in rows if row[key]]
        if values:
            result[key] = dict(min=min(values), max=max(values), median=statistics.median(values),
                               mean=statistics.mean(values), count=len(values))
    return result


def plot_trajectories(run, config_path, geometry, *, title=None, output=None):
    config = json.loads(config_path.read_text())
    scene = Path(config["artifacts"]["scene"]["path"])
    transform = json.loads(Path(config["artifacts"]["transform"]["path"]).read_text())
    if mi.variant() is None:
        mi.set_variant("llvm_ad_rgb")
    export = Similarity(**transform["export_frame"])

    def horizontal(points):
        # Keep NaNs as gaps in recorded trajectories.
        return (((np.asarray(points)-export.translation)@export.basis)/export.scale)[:,:2]

    fig,ax = plt.subplots(figsize=(11,9),layout="constrained")
    for layer,triangles in map_triangles(scene,export):
        color = "#c8cfda" if layer=="roads" else "#6c7888"
        ax.add_collection(PolyCollection(triangles,facecolors=color,edgecolors="none",alpha=.85))
    for vehicle in sorted({row["vehicle_id"] for row in geometry}):
        points = [row for row in geometry if row["vehicle_id"]==vehicle]
        # An invalid projected position becomes a gap. Geometric flags remain visible.
        xy = horizontal([json.loads(r["actor"]) if r["actor"] else [np.nan]*3 for r in points])
        bad = np.array([r["status"]!="ok" for r in points])
        ax.plot(*np.where(bad[:,None],np.nan,xy).T,label=vehicle)
        if bad.any():
            ax.scatter(*xy[bad].T,marker="x",c="#d62728",zorder=4,label=f"{vehicle} auffällig")
    rsu_file=run/"rsu.json"
    if rsu_file.exists():
        rsu=json.loads(rsu_file.read_text())
        x,y=horizontal([rsu["ground"]])[0]
        ax.scatter(x,y,marker="^",s=90,c="#24262b",label="RSU",zorder=6)
    ax.autoscale()
    ax.set(aspect="equal",xlabel="Lokales Ost [m]",ylabel="Lokales Nord [m]",
           title=title or ("F1 · RSU und Fahrzeugtrajektorien" if rsu_file.exists() else "A1 · vollständige Posen auf der WP4-Szene"))
    if all(r["status"]=="ok" for r in geometry):
        ax.text(.02,.02,f"{len(geometry)}/{len(geometry)} Posen geometrisch unauffällig",transform=ax.transAxes,
                bbox={"facecolor":"white","alpha":.9,"edgecolor":"none"})
    ax.legend()
    fig.savefig(output or run/"trajektorien.png",dpi=160)
    plt.close(fig)


def main(run, config_path):
    geometry = csv_rows(run/"geometry.csv")
    channels = csv_rows(run/"channel.csv")
    plot_trajectories(run,config_path,geometry)

    elapsed=np.array([float(r["elapsed_s"]) for r in channels])
    status_intervals=[]
    for (status,connection),group in groupby(channels,key=lambda row:(row["status"],row["connection"])):
        rows=list(group)
        status_intervals.append(dict(status=status,connection=connection,count=len(rows),
                                     first_s=float(rows[0]["elapsed_s"]),last_s=float(rows[-1]["elapsed_s"])))
    fig,axes=plt.subplots(4,2,figsize=(13,11),layout="constrained",sharex=True)
    for ax,keys,label in zip(axes.flat,[
        ["distance_m"],["pathloss_db","fspl_db"],["delta_fspl_db"],["num_paths"],
        ["earliest_delay_ns"],["rms_delay_spread_ns"],["rt_wall_s"]],
        ["Antennenabstand [m]","Pfaddämpfung [dB]","Sionna − FSPL [dB]","Gültige Pfade",
         "Früheste Laufzeit [ns]","RMS Delay Spread [ns]","Solver + Extraktion [s]"]):
        for key in keys:
            # NaN breaks the line across no-path and invalid intervals.
            values=[float(row[key]) if row[key] else np.nan for row in channels]
            ax.plot(elapsed,values,label={"pathloss_db":"Sionna","fspl_db":"FSPL"}.get(key,key))
        for interval in status_intervals:
            if interval["status"]!="ok":
                ax.axvspan(interval["first_s"]-.1,interval["last_s"]+.1,
                           color="#d3d9e3" if interval["status"]=="no_paths" else "#e4978f",alpha=.6)
        ax.set(ylabel=label,xlabel="Simulationszeit [s]")
        ax.grid(alpha=.22)
        if len(keys)>1:
            ax.legend()
    axes[3,1].set_visible(False)
    fig.suptitle(f"{channels[0]['link_id']} · 5,9 GHz · Grau: kein Pfad gefunden")
    fig.savefig(run/"kanalverlauf.png",dpi=160)
    summary=dict(links=dict(Counter(r["connection"] or r["status"] for r in channels)),
                 intervals=status_intervals,
                 channel=stats(channels,("distance_m","fspl_db","pathloss_db","delta_fspl_db","num_paths",
                                         "earliest_delay_ns","mean_delay_ns","rms_delay_spread_ns","rt_wall_s")),
                 geometry=stats(geometry,("actor_clearance_m","antenna_clearance_m","road_height_residual_m")))
    (run/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("config",type=Path)
    args = parser.parse_args()
    main(args.run,args.config)
