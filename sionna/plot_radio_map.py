"""Generate comparable spatial and point-probe figures from the saved WP10 data."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import BoundaryNorm, ListedColormap, TwoSlopeNorm
from matplotlib.patches import Patch
import mitsuba as mi
import numpy as np

from radio_map_grid import aggregate, loss_db
from replay_inputs import read_json
from run_radio_map import load_archive
from scene_geometry import map_triangles


def render(folder):
    run = read_json(folder/"run.json")
    with np.load(folder/"radio_map.npz") as data:
        fields = {k:data[k] for k in data.files}
    _,_,files,_,_,transform,_,station = load_archive(run["config"])
    render_probes(folder,run,*render_spatial(folder,run,fields,files["scene"],transform,station))


def render_spatial(folder,run,fields,scene,transform,station,*,label="F1"):
    # The geometry is already exported and hash-checked. No rays are traced here.
    mi.set_variant("scalar_rgb")
    layers = list(map_triangles(scene,transform.export))
    extent = run["grid"]["bounds"]
    station_xy = (station["antenna"][0],-station["antenna"][2])
    sionna = fields["sionna_db"]
    fspl = np.where(fields["fspl_status"]=="valid",fields["fspl_db"],np.nan)
    finite = np.concatenate((sionna[np.isfinite(sionna)],fspl[np.isfinite(fspl)]))
    limits = tuple(map(float,np.quantile(finite,[.01,.99])))
    scale = dict(cmap="viridis_r",vmin=limits[0],vmax=limits[1])

    def base(ax,title,bounds=extent):
        ax.set(title=title,xlabel="Lokales Ost [m]",ylabel="Lokales Nord [m]",
               aspect="equal",xlim=bounds[:2],ylim=bounds[2:])
        ax.set_facecolor("#edf0f3")
        for layer,triangles in layers:
            fill = "#241913" if layer=="buildings" else "#f8fafc"
            ax.add_collection(PolyCollection(triangles,facecolors=fill,edgecolors="none",
                                             alpha=.30 if layer=="buildings" else .18,zorder=3))
        if bounds[0]<=station_xy[0]<=bounds[1] and bounds[2]<=station_xy[1]<=bounds[3]:
            ax.scatter(*station_xy,marker="^",s=74,c="#2d69d3",edgecolor="white",linewidth=1,zorder=7)
            ax.annotate("RSU",station_xy,xytext=(7,-12),textcoords="offset points",weight="bold",fontsize=8,zorder=8)

    def image(ax,a,title,bounds=extent,**view):
        base(ax,title,bounds)
        return ax.imshow(a,extent=bounds,origin="lower",interpolation="nearest",zorder=1,**view)

    def save(fig,name):
        fig.savefig(folder/f"{name}.png",dpi=155)
        plt.close(fig)

    out_scale = {}
    for key,arr,title in (("fspl",fspl,"Analytische Freiraumdämpfung"),("sionna",sionna,"Sionna RT · Zellfläche")):
        fig,ax = plt.subplots(figsize=(6,8),layout="constrained")
        pic = image(ax,arr,title,**scale)
        fig.colorbar(pic,ax=ax,label="Pathloss [dB]",extend="both")
        save(fig,key)
        out_scale[key] = arr
    fig,axes = plt.subplots(1,2,figsize=(10,7),layout="constrained",sharex=True,sharey=True)
    for ax,key,title in zip(axes,("fspl","sionna"),("FSPL · Zellmittelpunkt","Sionna RT · Zellfläche")):
        pic = image(ax,out_scale[key],title,**scale)
    fig.colorbar(pic,ax=axes,label="Pathloss [dB]",extend="both")
    save(fig,"vergleich")

    fig,ax = plt.subplots(figsize=(6,8),layout="constrained")
    delta = fields["delta_db"]
    bound = max(float(np.nanquantile(abs(delta),.98)),1)
    pic = image(ax,delta,"Sionna minus FSPL",cmap="coolwarm",norm=TwoSlopeNorm(0,vmin=-bound,vmax=bound))
    fig.colorbar(pic,ax=ax,label="Differenz [dB]",extend="both")
    save(fig,"differenz")

    def categories(names,colors,labels,values,name,title):
        fig,ax = plt.subplots(figsize=(6,8),layout="constrained")
        index = np.full(values.shape,np.nan)
        for k,key in enumerate(names):
            index[values==key] = k
        image(ax,index,title,cmap=ListedColormap(colors),norm=BoundaryNorm(np.arange(len(names)+1)-.5,len(names)))
        ax.legend(handles=[Patch(facecolor=c,label=t) for c,t in zip(colors,labels)],loc="upper right",fontsize=8)
        save(fig,name)

    states = np.where((fields["status"]=="positive")&fields["road_hit"],"positive_road",fields["status"])
    categories(("positive_road","positive","zero","excluded","technical_error"),
               ("#0c766e","#83bea9","#101319","#bac2cc","#e474b5"),
               ("Positiv · Straßenmesh","Positiv · außerhalb Straßenmesh","Null geschätzt",
                "Unter Dachprojektion","Technischer Fehler"),
               states,"zustaende","Auswertbarkeit und Straßenmesh")
    names = ("green","orange","red","black","gray")
    categories(names,[run["palette"]["colors"][k] for k in names],
               ("≤ 85 dB","> 85 bis 100 dB","> 100 dB","Null geschätzt","Ausgeschlossen oder ungültig"),
               fields["color_class"],"daempfungsklassen","Experimentelle Dämpfungsklassen · Sionna RT")

    fig,ax = plt.subplots(figsize=(6,8),layout="constrained")
    pic = image(ax,sionna,f"Sionna-Radio-Map und {label}-Trajektorien",**scale)
    trajectories = read_json(folder/"trajectories.json")
    for actor in sorted({p["vehicle"] for p in trajectories}):
        pts = [p["antenna"] if p["geometry_status"]=="ok" else [np.nan]*3
               for p in trajectories if p["vehicle"]==actor]
        pts = np.asarray(pts)
        ax.plot(pts[:,0],-pts[:,2],label=actor,linewidth=1.5,zorder=5)
    ax.legend(loc="upper right")
    fig.colorbar(pic,ax=ax,label="Pathloss [dB]",extend="both")
    save(fig,f"{label.lower()}_trajektorien")

    return image,scale,save


def render_probes(folder,run,image,scale,save):
    # WP10-only point and patch comparisons use their separately measured samples.

    probes = read_json(folder/"point_comparison.json")
    fig,ax = plt.subplots(figsize=(11,4),layout="constrained")
    direct,reverse = probes[::2],probes[1::2]
    grid = np.arange(len(direct))
    for label,marker,rows,k in (
        ("FSPL","x",direct,"fspl_db"),("Zellfläche","s",direct,"map_db"),
        ("Punkt RSU → Zelle","o",direct,"pathloss_db"),("Punkt Zelle → RSU","^",reverse,"pathloss_db"),
    ):
        vals = [row[k] if row[k] is not None else np.nan for row in rows]
        ax.scatter(grid,vals,label=label,marker=marker)
    ax.set_xticks(grid,[r["stratum"].replace("_"," ") for r in direct],rotation=20)
    ax.set(ylabel="Pathloss [dB]",title="Zellschätzung und punktbasierte Kanäle · fehlende Werte ohne Marker")
    ax.grid(alpha=.22)
    ax.legend()
    save(fig,"punktvergleich")

    fig,axes = plt.subplots(1,3,figsize=(12,5),layout="constrained",sharex=True,sharey=True)
    coarse = np.load(folder/"probe_5m_high.npy")
    fine = np.load(folder/"probe_2m_high.npy")
    patch = run["config"]["patch"]
    for ax,a,title in zip(axes[:2],(coarse,fine),("5 m","2 m")):
        pic = image(ax,loss_db(a),title,patch,**scale)
    fig.colorbar(pic,ax=axes[:2],label="Pathloss [dB]",extend="both")
    diff = loss_db(aggregate(fine,2,10))-loss_db(aggregate(coarse,5,10))
    pic = image(axes[2],diff,"2 m minus 5 m · 10-m-Flächen",patch,cmap="coolwarm",vmin=-5,vmax=5)
    fig.colorbar(pic,ax=axes[2],label="Differenz [dB]",extend="both")
    save(fig,"rastervergleich")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    render(p.parse_args().folder)
