"""Provenance and synchronized mobility input for offline channel replays."""

import json
import math
from pathlib import Path
import sys

import numpy as np

from coordinate_transform import ProjectedMapTransform, xyz_array
from mobility_replay import RX, TX, inspect_frames, require_file_hashes

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from map_manifest import file_identity, scene_identity


def read_json(path):
    return json.loads(path.read_text())


def load_inputs(config):
    files = require_file_hashes(config["artifacts"], file_identity)
    report = read_json(files["report"])
    meta = read_json(files["transform"])
    wp4 = read_json(files["wp4_validation"])
    if not wp4.get("checks") or not all(wp4["checks"].values()):
        raise ValueError("The WP4 alignment checks must have passed")
    run_root = files["scene"].parent.parent
    scene_id = scene_identity(files["scene"],run_root)
    if scene_id != meta["scene_identity"]:
        raise ValueError("Scene or referenced mesh differs from WP4")
    identities = {"osm":config["artifacts"]["osm"]["sha256"],"xodr":config["artifacts"]["xodr"]["sha256"],
                  "scene":scene_id["sha256"]}
    transform = ProjectedMapTransform.from_manifest(meta, **{k+"_sha256":v for k,v in identities.items()})
    recording = config.get("recording", {"scenario_id":"A1","seeds":{TX:61,RX:202644}})
    if (report["report"]["scenario"]["id"] != recording["scenario_id"]
            or not report["evaluation"]["mobility_pass"]
            or report["report"]["xodr_sha256"] != identities["xodr"]):
        raise ValueError("Unexpected mobility recording or XODR")
    cars = report["report"]["vehicles"]
    if {key:v["seed"] for key,v in cars.items()} != recording["seeds"]:
        raise ValueError("Vehicle seeds differ from the pinned recording")
    model = report["report"]["profile"]["vehicle"]
    measured = read_json(files["antenna_measurement"])
    antenna = xyz_array(meta["virtual_antenna_local_m"])
    expected = xyz_array(measured["center"]).copy()
    expected[2] += measured["extent"][2]+.1
    if (model["blueprint"] != "vehicle.tesla.model3" or not np.allclose(model["bounds_extent_m"],measured["extent"])
            or not np.allclose(antenna,expected,rtol=0,atol=1e-8)):
        raise ValueError("The pilot model differs from the measured WP4 antenna geometry")
    antenna_model = meta["em_polarization"]
    if (antenna_model["pattern"], antenna_model["polarization"],antenna_model["orientation_rad"]) != (
            "iso","V",[0,0,-math.pi/2]):
        raise ValueError("Unexpected antenna pattern or orientation")
    with files["frames"].open() as stream:
        frames = list(map(json.loads,stream))
    observations = inspect_frames(frames,{k:v["actor_id"] for k,v in cars.items()})
    return files, identities, meta, transform, frames, observations
