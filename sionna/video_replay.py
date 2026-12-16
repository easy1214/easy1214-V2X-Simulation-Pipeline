"""Geometry and identity checks for the archived F1 visual replay."""

from dataclasses import dataclass
import csv
import json
import math

import numpy as np

from coordinate_transform import carla_rotation
from mobility_replay import require_file_hashes
from replay_inputs import load_inputs, read_json
from map_manifest import file_identity


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    fov: float

    def __post_init__(self):
        if self.width<=0 or self.height<=0 or not 0<self.fov<180:
            raise ValueError("Invalid image dimensions or horizontal FOV")

    def project(self, points, world_to_camera):
        p = np.asarray(points,dtype=float)
        m = np.asarray(world_to_camera,dtype=float)
        if p.shape[-1]!=3 or m.shape!=(4,4) or not np.isfinite(p).all() or not np.isfinite(m).all():
            raise ValueError("Invalid camera inputs")
        c = p @ m[:3,:3].T + m[:3,3]
        depth = c[...,0]
        f = self.width/(2*math.tan(math.radians(self.fov)/2))
        with np.errstate(divide="ignore",invalid="ignore"):
            xy = np.stack((self.width/2+f*c[...,1]/depth,self.height/2-f*c[...,2]/depth),axis=-1)
        valid = (depth>0) & (xy[...,0]>=0) & (xy[...,0]<self.width) & (xy[...,1]>=0) & (xy[...,1]<self.height)
        return xy,valid


def world_points(position,angles,local):
    return np.asarray(position)+np.asarray(local) @ carla_rotation(angles).T


def indicator_anchor(center,extent):
    return [center[0],center[1],center[2]+extent[2]+.55]


def recover_xodr_readback(text):
    """Reverse CARLA 0.9.15's observed widening of signed UTF-8 bytes."""
    return b"".join(bytes([ord(char)&255]) if 0xff80<=ord(char)<=0xffff else char.encode("utf-8")
                    for char in text)


def check_actors(mapping,expected):
    if set(mapping)!=set(expected) or len(set(mapping.values()))!=len(mapping):
        raise ValueError("Missing or repeated replay actor ID")


def index_overlay(rows,frames,vehicles,station,scenario="F1"):
    by_frame = {f["frame"]:f for f in frames}
    table = {}
    for row in rows:
        key = (int(row["frame"]),row["vehicle_id"],row["model"])
        if (key in table or key[0] not in by_frame or key[1] not in vehicles or key[2] not in ("fspl","sionna_rt")
                or row["rsu_id"]!=station or row["link_id"]!=f"{key[1]}->{station}"
                or row["scenario_id"]!=scenario or int(row["world_id"])!=by_frame[key[0]]["world_id"]
                or float(row["elapsed_s"])!=by_frame[key[0]]["elapsed_s"]):
            raise ValueError(f"Incompatible overlay row {key}")
        table[key] = row
    if len(table)!=len(frames)*len(vehicles)*2:
        raise ValueError("Incomplete overlay grid")
    return table


def validated_overlay(states, frames, observations, recorded, metadata):
    vehicles = metadata["vehicle_ids"]
    original = {key:recorded["vehicles"][key]["actor_id"] for key in vehicles}
    check_actors(original,vehicles)
    _,rsu = next(iter(metadata["stations"].items()))
    for frame,(found,issues) in zip(frames,observations,strict=True):
        if issues or set(found)!=set(vehicles):
            raise ValueError("Visual replay requires all original CARLA poses")
        for key in vehicles:
            car = found[key]
            for model in ("fspl","sionna_rt"):
                row = states[frame["frame"],key,model]
                if (int(row["actor_id"])!=original[key]
                        or any(json.loads(row[field])!=expected for field,expected in (
                            ("position_carla_m",car["position"]),("orientation_carla_deg",car["orientation_deg"]),
                            ("rsu_antenna_carla_m",rsu["antenna_carla_road_equivalent"])))):
                    raise ValueError("Overlay pose differs from the original recording")


def load_video_input(config):
    files = require_file_hashes(config["sources"],file_identity)
    wp8_config,wp8 = (read_json(files[key]) for key in ("wp8_config","wp8_run"))
    wp8_paths = require_file_hashes(wp8_config["sources"],file_identity)
    wp7_config = read_json(wp8_paths["wp7_config"])
    inputs,ids,_,transform,frames,observations = load_inputs(wp7_config)
    wp7 = read_json(wp8_paths["wp7_run"])
    if (wp8["sources"]!=wp8_config["sources"] or wp8["wp7_artifacts"]!=wp7_config["artifacts"]
            or wp8["identities"]!=ids or wp8["stations"]!=wp7["stations"] or len(wp8["stations"])!=1
            or wp8["scenario_id"]!="F1" or wp8["frequency_hz"]!=5.9e9 or wp8["channel_rate_hz"]!=5
            or wp8["frames"]!=1200 or wp8["frame_step_s"]!=.05):
        raise ValueError("Unexpected WP8 archive")
    recorded = read_json(inputs["report"])["report"]
    profile = recorded["profile"]
    vehicles = wp8["vehicle_ids"]
    station = next(iter(wp8["stations"]))
    with files["wp8_states"].open() as stream:
        states = index_overlay(csv.DictReader(stream),frames,vehicles,station)
    validated_overlay(states,frames,observations,recorded,wp8)
    return inputs,ids,transform,frames,profile,wp8,states


class FrameJoin:
    """Assign delayed camera packets only by the actual CARLA tick ID."""

    def __init__(self):
        self.pending = {}
        self.seen = set()
        self.ignored = set()
        self.source = set()

    def expect(self,tick,record):
        if tick in self.pending or tick in self.ignored or tick in self.seen or record["source_frame"] in self.source:
            raise ValueError("Duplicate replay or source frame")
        self.source.add(record["source_frame"])
        self.pending[tick] = record

    def ignore(self,tick):
        if tick in self.pending or tick in self.ignored or tick in self.seen:
            raise ValueError("Repeated guard frame")
        self.ignored.add(tick)

    def receive(self,sensor_frame):
        if sensor_frame in self.seen:
            raise ValueError(f"Duplicate RGB frame {sensor_frame}")
        self.seen.add(sensor_frame)
        if sensor_frame in self.ignored:
            return None
        if sensor_frame not in self.pending:
            raise ValueError(f"Unexpected RGB frame {sensor_frame}")
        return self.pending.pop(sensor_frame)

    def finish(self):
        if self.pending:
            raise ValueError(f"Missing RGB frames: {sorted(self.pending)}")


def validate_capture(rows,source_ids):
    for name in ("source_frame","sensor_frame","replay_frame","image_index"):
        if len({r[name] for r in rows})!=len(rows):
            raise ValueError(f"Repeated capture {name}")
    ordered = sorted(rows,key=lambda row:row["image_index"])
    if ([r["source_frame"] for r in ordered]!=list(source_ids)
            or [r["image_index"] for r in ordered]!=list(range(len(source_ids)))
            or any(r["sensor_frame"]!=r["replay_frame"] for r in ordered)):
        raise ValueError("Incomplete or misaligned capture")
    return ordered
