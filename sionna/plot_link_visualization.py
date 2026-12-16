"""One map renderer for paired still images and the interactive replay."""

from collections import defaultdict

import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.widgets import Button, Slider
import mitsuba as mi
import numpy as np

from channel_metrics import FREQUENCY_HZ
from link_visualization import MODELS
from mobility_replay import FRAME_STEP_S
from scene_geometry import map_triangles


MODEL_LABELS = {"fspl":"Analytische Freiraumdämpfung (FSPL)","sionna_rt":"Sionna Ray Tracing"}
STATE_LABELS = {"no_paths":"kein Pfad","invalid_geometry":"Geometrie ungültig",
                "missing_endpoint":"Endpunkt fehlt","missing_sample":"Stützstelle fehlt","stale":"veraltet",
                "invalid_value":"ungültiger Wert","invalid_input":"ungültige Position",
                "geometry_error":"Geometriefehler","solver_error":"Solverfehler","zero_gain":"Verstärkung null"}


class ComparisonMap:
    def __init__(self, rows, stations, palette, scene, export, rate_hz, interactive=False,
                 *, frequency_hz=FREQUENCY_HZ):
        self.by_frame = defaultdict(lambda: defaultdict(list))
        for row in rows:
            self.by_frame[row["frame"]][row["model"]].append(row)
        self.frames = tuple(sorted(self.by_frame))
        self.fig, axes = plt.subplots(1,2,figsize=(13,9),sharex=True,sharey=True)
        self.fig.subplots_adjust(left=.085,right=.97,top=.89,bottom=.22,wspace=.16)
        self.time_label = self.fig.suptitle("",y=.97,fontsize=15,weight="bold")
        self.notes = self.fig.text(.5,.112,"",ha="center",va="top",fontsize=8)
        self.fig.text(.5,.161,f"Experimentelle Dämpfungsklassen [dB]  ·  {rate_hz:g}-Hz-Stützstellen, "
                      f"{1/FRAME_STEP_S:g}-Hz-Posen",
                      ha="center",fontsize=10,weight="bold")
        self.export = export
        self.frequency_hz = frequency_hz
        mi.set_variant("scalar_rgb")
        self.backend = mi.variant()
        layers = list(map_triangles(scene,export))
        bounds = np.concatenate([points.reshape(-1,2) for _,points in layers])
        lo,hi = bounds.min(axis=0)-20,bounds.max(axis=0)+20
        self.artists = {}
        for ax,model in zip(axes,MODELS):
            ax.set(title=MODEL_LABELS[model],xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),
                   aspect="equal",xlabel="Lokales Ost [m]")
            if model=="fspl":
                ax.set_ylabel("Lokales Nord [m]")
            ax.set_facecolor("#f6f7f9")
            ax.set_axisbelow(True)
            ax.grid(color="#e6e9ed",linewidth=.45)
            for layer,points in layers:
                color = "#c4cad2" if layer=="roads" else "#8d99a8"
                ax.add_collection(PolyCollection(points,facecolors=color,edgecolors="none",
                                                  zorder=2 if layer=="roads" else 1))
            for key,station in stations.items():
                east,north = self.horizontal(station["ground"])
                ax.scatter(east,north,marker="^",s=92,c="#205ba4",edgecolors="white",zorder=4)
                ax.annotate(key,(east,north),xytext=(0,-13),textcoords="offset points",ha="center",
                            color="#1e4c85",fontsize=8,weight="bold",zorder=6)
            artists = {}
            for row in self.by_frame[self.frames[0]][model]:
                point = ax.scatter([],[],s=117,edgecolors="#ffffff",linewidths=1.3,zorder=6)
                text = ax.annotate("",(0,0),xytext=(8,6),textcoords="offset points",fontsize=8.5,
                                   weight="bold",zorder=8,bbox=dict(facecolor="white",edgecolor="none",alpha=.85,pad=1))
                arrow, = ax.plot([],[],color="#273647",linewidth=2,zorder=5,solid_capstyle="round")
                receiver = None
                if "receiver_position_sionna_m" in row:
                    marker = ax.scatter([],[],marker="D",s=74,c="#205ba4",edgecolors="white",zorder=6)
                    label = ax.annotate("", (0,0), xytext=(8,6), textcoords="offset points", fontsize=8,
                                        color="#1e4c85", weight="bold", zorder=8)
                    receiver = marker,label
                artists[row["link_id"]] = (point,text,arrow,receiver)
            self.artists[model] = artists
        green,orange = palette.green_max_db,palette.orange_max_db
        labels = (f"≤ {green:g} dB",f"> {green:g} bis {orange:g} dB",f"> {orange:g} dB",
                  "Kein Pfad gefunden","Daten fehlen oder sind ungültig")
        handles = [Line2D([],[],marker="o",color=palette.colors[key],linestyle="none",label=label)
                   for key,label in zip(("green","orange","red","black","gray"),labels)]
        self.fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.126),
                        ncol=5,frameon=False,fontsize=9)
        self.set_frame(self.frames[0])
        if interactive and len(self.frames)>1:
            self.add_controls()

    def horizontal(self, xyz):
        return self.export.inverse(xyz)[:2]

    def set_frame(self, frame):
        selected = self.by_frame[frame]
        sample = selected[MODELS[0]][0]
        frequency = f"{self.frequency_hz/1e9:g}".replace(".",",")
        self.time_label.set_text(
            f"{sample['scenario_id']}  ·  {sample['elapsed_s']:.2f} s  ·  CARLA-Frame {frame}  ·  "
            f"{frequency} GHz")
        lines = []
        for model in MODELS:
            parts = []
            for row in selected[model]:
                point,text,arrow,receiver = self.artists[model][row["link_id"]]
                if receiver is not None:
                    peer = row.get("receiver_position_sionna_m")
                    marker,label=receiver
                    marker.set_visible(peer is not None)
                    label.set_visible(peer is not None)
                    if peer is not None:
                        en=self.horizontal(peer)
                        marker.set_offsets(en[None,:])
                        label.xy=tuple(en)
                        label.set_text(row["receiver_id"])
                pose = row["position_sionna_m"]
                visible = pose is not None
                for artist in (point,text,arrow):
                    artist.set_visible(visible)
                if visible:
                    en = self.horizontal(pose)
                    point.set_offsets(en[None,:])
                    point.set_facecolor(row["color_hex"])
                    text.xy = tuple(en)
                    text.set_text(row["vehicle_id"])
                    heading = np.asarray(row["heading_local_en"])
                    length = np.linalg.norm(heading)
                    tip = en + 28*heading/length if length>1e-8 else en
                    arrow.set_data(*np.stack((en,tip)).T)
                value = (f"{row['pathloss_db']:.1f} dB" if row["status"]=="valid"
                         else STATE_LABELS.get(row["status"],row["status"]))
                age = (f" ({row['age_s']*1000:.0f} ms gehalten)"
                       if row["timing"]=="held" and row["status"] in ("valid","no_paths") else "")
                label_id = row["link_id"].replace("->"," → ") if receiver is not None else row["vehicle_id"]
                parts.append(f"{label_id}  {value}{age}")
            label = "FSPL" if model=="fspl" else "Sionna RT"
            for offset in range(0,len(parts),4):
                lines.append((label if offset==0 else "           ")+"   "+"     ·     ".join(parts[offset:offset+4]))
        self.notes.set_text("\n".join(lines))

    def add_controls(self):
        self.slider = Slider(self.fig.add_axes([.18,.043,.69,.024]),"Frame",
                             self.frames[0],self.frames[-1],valinit=self.frames[0],
                             valstep=np.array(self.frames),valfmt="%d")
        self.button = Button(self.fig.add_axes([.08,.031,.072,.045]),"Start")
        self.timer = self.fig.canvas.new_timer(interval=round(FRAME_STEP_S*1000))
        self.playing = False

        def update(frame):
            self.set_frame(int(frame))
            self.fig.canvas.draw_idle()

        def advance():
            current = int(self.slider.val)
            if current < self.frames[-1]:
                self.slider.set_val(self.frames[np.searchsorted(self.frames,current,side="right")])
            else:
                toggle(None)

        def toggle(_event):
            self.playing = not self.playing
            self.button.label.set_text("Pause" if self.playing else "Start")
            if self.playing:
                if int(self.slider.val)==self.frames[-1]:
                    self.slider.set_val(self.frames[0])
                self.timer.start()
            else:
                self.timer.stop()
            self.fig.canvas.draw_idle()

        self.slider.on_changed(update)
        self.timer.add_callback(advance)
        self.button.on_clicked(toggle)
        self.fig.canvas.mpl_connect("close_event",lambda _:self.timer.stop())

    def show(self):
        plt.show()
