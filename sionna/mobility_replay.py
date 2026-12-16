"""Integrity checks and deterministic sampling for synchronized two-car replay."""

import math
from pathlib import Path
import time

import numpy as np

from coordinate_transform import antenna_center, xyz_array
from channel_metrics import (C_M_S, antenna_distance, free_space_pathloss_db, power_gain_db,
                             sionna_indirect_path_indices, sionna_link_metrics)


FRAME_STEP_S = .05
FRAME_COUNT = 1200
TX, RX = "v1", "v2"
LINK_ID = f"{TX}->{RX}"


def _clock(value, expected):
    return math.isclose(value, expected, rel_tol=0, abs_tol=.0001)


def inspect_frames(frames, actors, count=FRAME_COUNT):
    """Reject structural/time errors. Mark missing or invalid observations per frame."""
    if len(frames) != count or not frames:
        raise ValueError(f"Expected {count} synchronized frames")
    if len(actors) < 2 or len(set(actors.values())) != len(actors):
        raise ValueError("Expected distinct actor IDs")
    origin = frames[0]
    if type(origin["world_id"]) is not int or type(origin["frame"]) is not int:
        raise ValueError("Unsupported world or frame ID")
    valid = []
    for index, frame in enumerate(frames):
        expected_time = index*FRAME_STEP_S
        if (type(frame["frame"]) is not int or frame["frame"] != origin["frame"]+index
                or frame["world_id"] != origin["world_id"] or frame.get("schema_version", 1) not in (1, 2)
                or not _clock(frame["elapsed_s"],expected_time)
                or not _clock(frame["simulation_time_s"],origin["simulation_time_s"]+expected_time)):
            raise ValueError(f"Duplicate, missing, unsynchronized or incompatible frame at index {index}")
        found = {}
        for car in frame["vehicles"]:
            identity = car["vehicle_id"]
            if identity not in actors or identity in found or car["actor_id"] != actors[identity]:
                raise ValueError(f"Conflicting vehicle identity at frame {frame['frame']}")
            if car["frame"] != frame["frame"] or not _clock(car["elapsed_s"],expected_time):
                raise ValueError("Vehicle does not belong to the shared frame")
            found[identity] = car
        issues = {}
        for identity in actors:
            car = found.get(identity)
            if not car:
                issues[identity] = "missing_vehicle"
            elif car.get("valid") is not True:
                issues[identity] = "invalid_pose"
            else:
                try:
                    if any(xyz_array(car[key]).shape != (3,) for key in ("position","orientation_deg")):
                        raise ValueError("Expected XYZ triples")
                except (KeyError, ValueError, TypeError):
                    issues[identity] = "invalid_pose"
        if frame.get("schema_version",1) == 1:
            if set(actors) != {TX,RX}:
                raise ValueError("Legacy frame schema requires two vehicles")
            distances = [{"vehicle_ids":[TX,RX],"distance_3d_m":frame["distance_3d_m"]}]
        else:
            distances = frame["pairs"]
        pairs = set()
        for pair in distances:
            a,b = pair["vehicle_ids"]
            if a == b or a not in actors or b not in actors or frozenset((a,b)) in pairs:
                raise ValueError("Invalid pair identity in synchronized frame")
            pairs.add(frozenset((a,b)))
            if a not in issues and b not in issues:
                distance = math.dist(found[a]["position"],found[b]["position"])
                if pair["distance_3d_m"] is None or not _clock(pair["distance_3d_m"],distance):
                    raise ValueError(f"Invalid source pair distance at frame {frame['frame']}")
        if len(pairs) != len(actors)*(len(actors)-1)//2:
            raise ValueError("Missing synchronized vehicle pair")
        valid.append((found,issues))
    return valid


def sample_indices(frame_count, rate_hz):
    if not math.isfinite(rate_hz) or not 0 < rate_hz <= 1/FRAME_STEP_S:
        raise ValueError("Unsupported channel sample rate")
    stride = 1/(rate_hz*FRAME_STEP_S)
    if not math.isclose(stride, round(stride), abs_tol=1e-10):
        raise ValueError("Rate must divide 20 Hz exactly to avoid off-grid sampling")
    return range(0,frame_count,round(stride))


def pose_arrays(transform, positions, angles, antenna_offset, road_placement):
    raw = xyz_array(positions)
    road = xyz_array(road_placement)
    if road.shape != (3,):
        raise ValueError("Expected one documented scene road-placement vector")
    return transform.forward(raw)+road, transform.forward(antenna_center(raw,angles,antenna_offset))+road


def check_metrics(metrics, distance, direct):
    if metrics.status == "no_paths":
        return metrics.num_paths == 0 and metrics.total_gain == 0 and metrics.pathloss_db is None and not direct
    if metrics.status == "zero_gain":
        return metrics.num_paths > 0 and metrics.total_gain == 0 and metrics.pathloss_db is None
    if metrics.status != "ok" or metrics.num_paths <= 0 or metrics.total_gain <= 0:
        return False
    earliest = metrics.earliest_delay_s
    return (math.isclose(metrics.pathloss_db,-power_gain_db(metrics.total_gain),abs_tol=1e-9)
            and all(math.isfinite(p.delay_s) and p.delay_s >= 0 for p in metrics.paths)
            and math.isclose(earliest,min(p.delay_s for p in metrics.paths),abs_tol=1e-15)
            and earliest*C_M_S >= distance-.05
            and (not direct or any(abs(p.delay_s*C_M_S-distance)<=.05 for p in metrics.paths))
            and math.isfinite(metrics.rms_delay_spread_s) and metrics.rms_delay_spread_s >= 0
            and metrics.earliest_delay_s-1e-15 <= metrics.mean_delay_s <= max(p.delay_s for p in metrics.paths)+1e-15)


def require_file_hashes(entries, digest):
    paths = {key:Path(item["path"]) for key,item in entries.items()}
    for key,path in paths.items():
        if digest(path)["sha256"] != entries[key]["sha256"]:
            raise ValueError(f"Checksum mismatch: {key}")
    return paths

def frame_label(frame):
    return {"frame":frame["frame"],"elapsed_s":frame["elapsed_s"],
            "simulation_time_s":frame["simulation_time_s"],"world_id":frame["world_id"]}


CHANNEL_FIELDS = ("world_id","frame","elapsed_s","simulation_time_s","tx_id","rx_id","link_id","status",
                  "geometry_tx","geometry_rx","tx_position_m","rx_position_m","distance_m","fspl_db",
                  "pathloss_db","delta_fspl_db","total_gain","num_paths","earliest_delay_ns",
                  "mean_delay_ns","rms_delay_spread_ns","connection","direct_path","rt_wall_s","error")


def prepare_link(frame, endpoints, tx_id, rx_id, *, frequency_hz=None):
    tx,rx = (endpoints.get(key,{"status":"missing_vehicle","antenna":None}) for key in (tx_id,rx_id))
    result = dict.fromkeys(CHANNEL_FIELDS)
    result.update(**frame_label(frame),tx_id=tx_id,rx_id=rx_id,link_id=f"{tx_id}->{rx_id}",geometry_tx=tx["status"],
                  geometry_rx=rx["status"],tx_position_m=tx["antenna"],rx_position_m=rx["antenna"])
    if tx["antenna"] is not None and rx["antenna"] is not None:
        try:
            result["distance_m"] = antenna_distance(tx["antenna"],rx["antenna"])
            result["fspl_db"] = (free_space_pathloss_db(result["distance_m"]) if frequency_hz is None
                                 else free_space_pathloss_db(result["distance_m"],frequency_hz))
        except ValueError as error:
            return dict(result,status="invalid_input",error=str(error))
    if tx["status"]!="ok" or rx["status"]!="ok":
        statuses = {tx["status"],rx["status"]}
        result["status"] = ("missing_endpoint" if "missing_vehicle" in statuses
                            else "invalid_input" if "invalid_pose" in statuses
                            else "geometry_error" if "geometry_error" in statuses
                            else "invalid_geometry")
    elif result["distance_m"] is None:
        result["status"] = "invalid_input"
    return result


def complete_link(result, paths, *, rx_index=0, tx_index=0):
    metrics = sionna_link_metrics(paths,rx_index=rx_index,tx_index=tx_index)
    indirect = sionna_indirect_path_indices(paths,metrics,rx_index=rx_index,tx_index=tx_index)
    direct = metrics.num_paths > len(indirect)
    if not check_metrics(metrics,result["distance_m"],direct):
        raise ArithmeticError("Channel result failed the metric consistency gate")

    def ns(t):
        return None if t is None else t*1e9

    row = dict(result,status=metrics.status,connection=("direct" if direct else
                "indirect" if metrics.num_paths else "none"),direct_path=direct,
                pathloss_db=metrics.pathloss_db,
                delta_fspl_db=None if metrics.pathloss_db is None else metrics.pathloss_db-result["fspl_db"],
                num_paths=metrics.num_paths,total_gain=metrics.total_gain,earliest_delay_ns=ns(metrics.earliest_delay_s),
                mean_delay_ns=ns(metrics.mean_delay_s),rms_delay_spread_ns=ns(metrics.rms_delay_spread_s))
    return row, metrics.num_paths-len(indirect), len(indirect)


CHANNEL_ERRORS = (RuntimeError,ValueError,TypeError,ArithmeticError,AttributeError)


def calculate(frame, endpoints, solve, *, tx_id=TX, rx_id=RX):
    result = prepare_link(frame,endpoints,tx_id,rx_id)
    if result["status"] is not None:
        return dict(result,status="invalid_geometry")
    started = time.perf_counter()
    try:
        paths = solve(result["tx_position_m"],result["rx_position_m"])
        result, _, _ = complete_link(result,paths)
    except CHANNEL_ERRORS as error:
        result.update(status="calculation_error",error=str(error))
    return dict(result,rt_wall_s=time.perf_counter()-started)


def metric_comparison(a,b,db_tol,ns_tol):
    if any(a[k]!=b[k] for k in ("status","num_paths","direct_path")):
        return False
    if a["status"]=="no_paths":
        return True
    if a["status"]!="ok":
        return False
    return all(abs(a[k]-b[k])<=tol for k,tol in (
        ("pathloss_db",db_tol),("earliest_delay_ns",ns_tol),("mean_delay_ns",ns_tol),("rms_delay_spread_ns",ns_tol)))
