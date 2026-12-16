"""Paint the two archived channel models on one verified CARLA RGB series."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

from PIL import Image, ImageDraw, ImageFont

from replay_inputs import read_json
from video_replay import load_video_input, validate_capture
from map_manifest import write_manifest


MODELS = {"fspl":"Analytische Freiraumdämpfung","sionna_rt":"Sionna Ray Tracing"}
STATUS = {"no_paths":"kein Pfad","invalid_geometry":"Geometrie ungültig","missing_sample":"Stützstelle fehlt",
          "stale":"veraltet","missing_endpoint":"Endpunkt fehlt","solver_error":"Solverfehler",
          "invalid_input":"Eingabe ungültig","invalid_value":"Wert ungültig","geometry_error":"Geometriefehler"}
PANEL = "#142231"


def label(row):
    if row["status"]=="valid":
        loss = f"{float(row['pathloss_db']):.1f}".replace(".",",")
        value = f"{loss} dB"
    else:
        value = STATUS.get(row["status"],row["status"])
    if row["timing"]=="held" and row["status"] in ("valid","no_paths"):
        value += f" · {float(row['age_s'])*1000:.0f} ms alt"
    return value


def intersects(a,b):
    return a[0]<b[2] and a[2]>b[0] and a[1]<b[3] and a[3]>b[1]


def label_positions(points,station,size):
    """Stable layout reserves the station and moves conflicting labels upward."""
    width,height = size
    sx,sy = station
    taken = [(sx-47,sy-42,sx+47,sy+15)]
    taken.extend((x-10,y-10,x+10,y+10) for x,y in points.values())
    output = {}
    for key,(x,y) in sorted(points.items(),key=lambda pair:(pair[1][1],pair[0])):
        preferred = [(x+dx,y-dy) for dy in (19,67,115,163,211) for dx in (-121,15,-247,95,-335)]
        alternatives = sorted(((left,bottom) for left in range(16,width-242-15,124)
                                for bottom in range(145,height-76,48)),
                               key=lambda box:math.hypot(box[0]+121-x,box[1]-20-y))
        candidates=(*preferred,*alternatives)
        for left,bottom in candidates:
            rect = (left,bottom-41,left+242,bottom)
            if (rect[0]>=16 and rect[1]>=104 and rect[2]<=width-16 and rect[3]<=height-77
                    and not any(intersects(rect,other) for other in taken)):
                output[key] = rect
                taken.append(rect)
                break
        else:
            raise ValueError(f"No non-overlapping label position for {key}")
    return output


class Overlay:
    def __init__(self,wp8):
        self.wp8 = wp8
        self.colors = wp8["palette"]["colors"]
        font = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        bold = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        self.header = ImageFont.truetype(bold,28)
        self.id_font = ImageFont.truetype(bold,17)
        self.text = ImageFont.truetype(font,15)
        self.legend = ImageFont.truetype(font,17)

    def paint(self,base,record,model,states,positions):
        image = base.copy()
        draw = ImageDraw.Draw(image)
        w,h = image.size
        t = f"{record['source_time_s']:.2f}".replace(".",",")
        draw.rounded_rectangle((24,19,752,105),14,fill=PANEL)
        draw.text((43,27),MODELS[model],font=self.header,fill="white")
        scenario=self.wp8["scenario_id"]
        carrier=f"{self.wp8['frequency_hz']/1e9:g}".replace(".",",")
        rate=self.wp8["channel_rate_hz"]
        draw.text((45,68),f"{scenario}  ·  t = {t} s  ·  {carrier} GHz  ·  Kanalabtastung {rate:g} Hz",
                  font=self.legend,fill="#dbe7f2")
        sx,sy = record["rsu_px"]
        draw.line((sx,sy-14,sx,sy-34),fill="white",width=3)
        draw.polygon(((sx,sy-12),(sx-11,sy+8),(sx+11,sy+8)),fill="#246ecc",outline="white",width=2)
        draw.rounded_rectangle((sx-27,sy-42,sx+27,sy-20),5,fill="#144780",outline="white",width=1)
        draw.text((sx,sy-31),"RSU",anchor="mm",fill="white",font=self.text)
        for key,actor in record["vehicles"].items():
            state = states[record["source_frame"],key,model]
            if self.colors[state["color_class"]]!=state["color_hex"]:
                raise ValueError("Overlay color differs from WP8 palette")
            x,y = actor["anchor_px"]
            x0,y0,x1,y1 = positions[key]
            line = (x,y,(x0+x1)/2,y1)
            draw.line(line,fill=PANEL,width=4)
            draw.line(line,fill="white",width=2)
            draw.ellipse((x-6,y-6,x+6,y+6),fill=state["color_hex"],outline="white",width=2)
            draw.rounded_rectangle((x0,y0,x1,y1),8,fill=PANEL,outline="#e3edf6",width=2)
            draw.ellipse((x0+11,y0+12,x0+28,y0+29),fill=state["color_hex"],outline="white",width=2)
            draw.text((x0+35,y0+5),key,font=self.id_font,fill="white")
            draw.text((x0+35,y0+23),label(state),font=self.text,fill="#e1ecf5")
        draw.rounded_rectangle((25,h-69,w-25,h-19),12,fill=PANEL)
        draw.text((43,h-55),"Experimentelle Dämpfungsklassen",font=self.legend,fill="white")
        green = self.wp8["palette"]["green_max_db"]
        orange = self.wp8["palette"]["orange_max_db"]
        options = (("green",f"≤ {green:g} dB"),("orange",f"> {green:g} bis {orange:g} dB"),
                   ("red",f"> {orange:g} dB"),("black","Kein Pfad"),("gray","Ungültig oder fehlend"))
        x = 440
        for key,text in options:
            draw.ellipse((x,h-53,x+16,h-37),fill=self.colors[key],outline="white",width=2)
            draw.text((x+23,h-55),text,font=self.legend,fill="white")
            x += round(draw.textlength(text,font=self.legend))+78
        return image


def read_capture(folder,source_ids):
    meta = read_json(folder/"capture.json")
    if not meta["complete"]:
        raise ValueError("Capture is incomplete")
    with (folder/"rgb_index.jsonl").open() as stream:
        rows = validate_capture(list(map(json.loads,stream)),source_ids)
    if {r["image"] for r in rows}!={str(p.relative_to(folder)) for p in (folder/"rgb").glob("*.png")}:
        raise ValueError("RGB directory inventory differs from the capture index")
    identity = hashlib.sha256("".join(row["sha256"] for row in rows).encode()).hexdigest()
    if identity!=meta["base_sequence_sha256"]:
        raise ValueError("Capture sequence digest differs")
    return rows,identity


def main(args):
    config = read_json(args.config)
    _,_,_,frames,_,wp8,states = load_video_input(config)
    indices = config["pilot_frames"] if args.pilot else [f["frame"] for f in frames]
    records,identity = read_capture(args.capture,indices)
    render_overlays(args.capture,args.output,records,identity,wp8,states,
                    {20213,20392,20669,20670,20677,21412})


def render_overlays(capture_dir,out,records,identity,wp8,states,focus):
    started = time.monotonic()
    overlay = Overlay(wp8)
    out.mkdir(parents=True,exist_ok=False)
    for model in MODELS:
        (out/model).mkdir()
    examples = out/"vergleichsbilder"
    examples.mkdir()
    with (out/"overlay_index.jsonl").open("x") as stream:
        for record in records:
            image_path = capture_dir/record["image"]
            if hashlib.sha256(image_path.read_bytes()).hexdigest()!=record["sha256"]:
                raise ValueError(f"Unexpected base image bytes at {record['source_frame']}")
            with Image.open(image_path) as source:
                base = source.convert("RGB")
            positions = label_positions({k:v["anchor_px"] for k,v in record["vehicles"].items()},
                                        record["rsu_px"],base.size)
            output_images = {}
            example = Image.new("RGB",(2*base.width,base.height)) if record["source_frame"] in focus else None
            for i,model in enumerate(MODELS):
                image = overlay.paint(base,record,model,states,positions)
                path = out/model/f"{record['image_index']:06d}.png"
                image.save(path,compress_level=1)
                output_images[model] = dict(path=str(path.relative_to(out)),
                                            sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                if example is not None:
                    example.paste(image,(i*base.width,0))
            if example is not None:
                example.save(examples/f"{record['source_frame']}.png",compress_level=1)
            stream.write(json.dumps(dict(source_frame=record["source_frame"],image_index=record["image_index"],
                                         base_sha256=record["sha256"],outputs=output_images,labels=positions))+"\n")
            stream.flush()
    write_manifest(out/"overlays.json",dict(images_per_model=len(records),base_sequence_sha256=identity,
                                                     seconds=time.monotonic()-started,
                                                     variants=list(MODELS),resolution=base.size))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config","capture","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--pilot",action="store_true")
    main(p.parse_args())
