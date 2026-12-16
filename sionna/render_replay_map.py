"""Render the existing synchronized WP8 map view for an offline video sequence."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from plot_link_visualization import ComparisonMap
from link_visualization import Palette
from replay_inputs import read_json
from video_replay import load_video_input


def main(args):
    inputs,_,transform,frames,_,wp8,states = load_video_input(read_json(args.config))
    render_map_sequence(args.output,inputs["scene"],transform,frames,wp8,states)


def render_map_sequence(out,scene,transform,frames,wp8,states):
    rows = []
    for source in states.values():
        row = dict(source)
        row["frame"] = int(row["frame"])
        for key in ("elapsed_s","age_s","pathloss_db"):
            row[key] = float(row[key]) if row[key] else None
        for key in ("position_sionna_m","heading_local_en"):
            row[key] = json.loads(row[key]) if row[key] else None
        rows.append(row)
    view = ComparisonMap(rows,wp8["stations"],Palette(**wp8["palette"]),scene,transform.export,
                         wp8["channel_rate_hz"],frequency_hz=wp8["frequency_hz"])
    view.fig.set_dpi(100)
    out.mkdir(parents=True,exist_ok=False)
    for i,frame in enumerate(frames):
        view.set_frame(frame["frame"])
        view.fig.canvas.print_png(out/f"{i:06d}.png",pil_kwargs={"compress_level":1})
    return view.fig.canvas.get_width_height()


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config",type=Path)
    p.add_argument("output",type=Path)
    main(p.parse_args())
