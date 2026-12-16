"""Experimental directed-link configuration and geometric RSU selection."""

from dataclasses import dataclass
import math
import re

import numpy as np

from channel_metrics import FREQUENCY_HZ
from coordinate_transform import xyz_array
from mobility_replay import sample_indices


def validate_radio_config(config, spec, antenna):
    if spec.get("frequency_hz", FREQUENCY_HZ) != FREQUENCY_HZ:
        raise ValueError("Only the validated 5.9 GHz carrier is supported")
    if spec.get("antenna", antenna) != antenna:
        raise ValueError("Configured antenna differs from WP4")
    sample_indices(1, config["rate_hz"])


def endpoint_id(value):
    return isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_]*", value) is not None


@dataclass(frozen=True)
class DirectedLink:
    tx: str
    rx: str

    @property
    def id(self):
        return f"{self.tx}->{self.rx}"


@dataclass(frozen=True)
class FleetScenario:
    links: tuple[DirectedLink, ...]
    stations: dict[str, str]

    @classmethod
    def from_config(cls, config, actors, antenna):
        spec = config["scenario"]
        validate_radio_config(config, spec, antenna)
        if spec["frequency_hz"] != FREQUENCY_HZ or spec["antenna"] != antenna:
            raise ValueError("Fleet scenario must declare the validated radio configuration")
        stations = dict(spec["stationary_artifacts"])
        if set(stations) & set(actors) or not all(endpoint_id(k) for k in (*actors, *stations)):
            raise ValueError("Invalid or conflicting endpoint IDs")
        if any(value not in config["artifacts"] for value in stations.values()):
            raise ValueError("Stationary endpoint requires a pinned placement artifact")
        links = tuple(DirectedLink(*pair) for pair in spec["links"])
        endpoints = set(stations) | set(actors)
        if (not links or len(set(links)) != len(links)
                or any(not {link.tx, link.rx} <= endpoints or link.tx == link.rx for link in links)):
            raise ValueError("Expected distinct directed links between configured endpoints")
        return cls(links, stations)


@dataclass(frozen=True)
class Scenario:
    mode: str
    tx: str
    rx: str
    rsu_height_m: float | None = None

    @classmethod
    def from_config(cls, config, actors, antenna):
        spec = config.get("scenario", {"mode": "v2v", "link": ["v1", "v2"]})
        validate_radio_config(config, spec, antenna)
        tx, rx = spec["link"]
        if tx == rx or not all(endpoint_id(s) for s in (tx,rx)):
            raise ValueError("Expected distinct stable endpoint IDs")
        if spec["mode"] == "v2v" and {tx,rx} <= set(actors):
            return cls("v2v",tx,rx)
        if spec["mode"] == "v2i" and rx not in actors and (tx == "auto" or tx in actors):
            height = float(spec["rsu_height_m"])
            if math.isfinite(height) and height > 0:
                return cls("v2i",tx,rx,height)
        raise ValueError("Unsupported or incompatible communication scenario")


def select_rsu(candidates):
    accepted = [item for item in candidates if item["status"] == "ok"]
    if not accepted:
        raise ValueError("No automatically verified roadside candidate")
    return min(accepted,key=lambda row:(row["center_distance_m"],row["id"]))


def stationary_endpoint(position):
    point = xyz_array(position,name="Stationary antenna")
    if point.shape != (3,):
        raise ValueError("A stationary endpoint needs one XYZ position")
    return {"status":"ok","antenna":tuple(map(float,point))}


def choose_reference_vehicle(endpoints, rsu):
    """Prioritize geometry coverage, then smallest median geometric separation."""
    rows = {}
    for frame in endpoints.values():
        for key,row in frame.items():
            rows.setdefault(key,[])
            if row["status"]=="ok":
                rows[key].append(math.dist(row["antenna"],rsu["antenna"]))
    rankings = [dict(vehicle_id=k, valid_frames=len(d),median_distance_m=float(np.median(d)))
                for k,d in rows.items() if d]
    if not rankings:
        raise ValueError("No geometrically usable vehicle")
    rankings.sort(key=lambda r:(-r["valid_frames"],r["median_distance_m"],r["vehicle_id"]))
    return rankings
