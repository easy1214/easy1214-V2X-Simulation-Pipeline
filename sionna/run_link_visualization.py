"""Verify archived F1 inputs and export 20 Hz paired display states and figures."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import resource
import time

import numpy as np

from channel_metrics import FREQUENCY_HZ, free_space_pathloss_db
from communication_scenario import FleetScenario
from coordinate_transform import carla_rotation
from link_visualization import MODELS, Palette, build_states, finite_db
from mobility_replay import FRAME_STEP_S, pose_arrays, require_file_hashes
from replay_inputs import load_inputs, read_json
from map_manifest import file_identity, write_manifest


def load_geometry(path, frames, observations, actor_ids, transform, meta):
    with path.open() as stream:
        raw = list(csv.DictReader(stream))
    archived = {}
    for row in raw:
        key = (int(row["frame"]),row["vehicle_id"])
        if key in archived:
            raise ValueError(f"Duplicate geometry pose: {key}")
        archived[key] = row
    if archived.keys() != {(frame["frame"],key) for frame in frames for key in actor_ids}:
        raise ValueError("Incomplete or unexpected pose inventory")
    poses, valid = {}, []
    for frame,(found,issues) in zip(frames,observations,strict=True):
        for vehicle in actor_ids:
            key = (frame["frame"],vehicle)
            row = archived[key]
            car = found.get(vehicle,{})
            actor = int(row["actor_id"]) if row["actor_id"] else None
            if int(row["world_id"])!=frame["world_id"] or actor!=car.get("actor_id") or not math.isclose(
                    float(row["elapsed_s"]),frame["elapsed_s"],rel_tol=0,abs_tol=1e-4):
                raise ValueError(f"Geometry archive does not match mobility frame {key}")
            if vehicle in issues and row["status"]!=issues[vehicle]:
                raise ValueError(f"Geometry archive does not match mobility status {key}")
            poses[key] = dict(actor_id=actor,geometry=row["status"])
            if vehicle not in issues:
                valid.append((key,car))
    if not valid:
        return poses
    xyz = np.asarray([car["position"] for _,car in valid])
    angles = np.asarray([car["orientation_deg"] for _,car in valid])
    actor,antenna = pose_arrays(transform,xyz,angles,meta["virtual_antenna_local_m"],
                               meta["road_placement_sionna_m"])
    forward = transform.direction(xyz,carla_rotation(angles)[..., :, 0])
    east_north = ((forward @ transform.export.basis)/transform.export.scale)[:, :2]
    for i,(key,car) in enumerate(valid):
        row = archived[key]
        for field,prediction in (("actor",actor[i]),("antenna",antenna[i])):
            if row[field]:
                agrees = math.dist(json.loads(row[field]),prediction)<=1e-8
            else:
                agrees = row["status"]!="ok"
            if not agrees:
                raise ValueError(f"Incompatible projection of {field} at {key}")
        poses[key].update(position_carla_m=car["position"],orientation_carla_deg=car["orientation_deg"],
                          position_sionna_m=actor[i].tolist(),antenna_sionna_m=antenna[i].tolist(),
                          heading_local_en=east_north[i].tolist())
    return poses


def load_channels(path, poses, stations):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in ("frame","world_id"):
            row[key] = int(row[key])
        for key in ("elapsed_s","simulation_time_s"):
            row[key] = float(row[key])
        if row["status"] not in ("ok","no_paths","solver_error","zero_gain"):
            continue
        pose = poses[row["frame"],row["tx_id"]]
        station = stations[row["rx_id"]]
        for field,expected in (("tx_position_m",pose["antenna_sionna_m"]),("rx_position_m",station["antenna"])):
            if math.dist(json.loads(row[field]),expected)>1e-8:
                raise ValueError(f"Unmatched antenna center at {row['frame']} for {row['link_id']}")
        loss = finite_db(row["fspl_db"])
        expected = free_space_pathloss_db(math.dist(pose["antenna_sionna_m"],station["antenna"]))
        if (row["geometry_tx"]!=pose["geometry"] or row["geometry_rx"]!=station["status"]
                or (loss is not None and not math.isclose(loss,expected,abs_tol=1e-8,rel_tol=0))):
            raise ValueError(f"Inconsistent geometry or archived FSPL at {row['frame']} for {row['link_id']}")
    return rows


def write_states(path, rows):
    with path.open("x",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow({key:json.dumps(value,separators=(",",":"),allow_nan=False)
                             if isinstance(value,(tuple,list)) else value for key,value in row.items()})


def choose_cases(rows, preferred_vehicle):
    paired = {}
    for row in rows:
        key = (row["frame"],row["link_id"])
        paired.setdefault(key,{})[row["model"]] = row
    pairs = list(paired.values())
    sampled = [pair for pair in pairs if pair["sionna_rt"]["timing"]=="sampled"]
    valid = [pair for pair in sampled if pair["sionna_rt"]["status"]==pair["fspl"]["status"]=="valid"]
    cases = {}
    for color in ("green","orange","red"):
        options = [pair for pair in valid if pair["sionna_rt"]["color_class"]==color]
        if options:
            cases[color] = min(options,key=lambda pair:pair["sionna_rt"]["frame"])
    options = [pair for pair in sampled if pair["sionna_rt"]["status"]=="no_paths" and pair["fspl"]["status"]=="valid"]
    if options:
        cases["kein_pfad"] = min(options,key=lambda pair:(pair["sionna_rt"]["vehicle_id"]!=preferred_vehicle,
                                                       pair["sionna_rt"]["frame"]))
    options = [p for p in valid if p["sionna_rt"]["color_class"]!=p["fspl"]["color_class"]]
    if options:
        cases["modellunterschied"] = max(options,key=lambda p:(p["sionna_rt"]["vehicle_id"]==preferred_vehicle,
                                         abs(p["sionna_rt"]["pathloss_db"]-p["fspl"]["pathloss_db"])))
    if "modellunterschied" in cases:
        row = cases["modellunterschied"]["sionna_rt"]
        after = paired.get((row["frame"]+1,row["link_id"]))
        if after and after["sionna_rt"]["timing"]=="held":
            cases["gehalten"] = after
    options = [p for p in pairs if p["sionna_rt"]["geometry_status"]!="ok"]
    if options:
        cases["geometrie"] = options[0]
    return cases


def prepare(config):
    files = require_file_hashes(config["sources"],file_identity)
    archive = read_json(files["wp7_config"])
    run = read_json(files["wp7_run"])
    paths,identities,meta,transform,frames,observations = load_inputs(archive)
    if (run["stage"]!="completed" or run["schema_version"]!=3 or run["identities"]!=identities
            or run["artifacts"]!=archive["artifacts"] or run["frequency_hz"]!=FREQUENCY_HZ
            or run["antenna"]!=meta["em_polarization"] or run["rate_hz"]!=archive["rate_hz"]
            or archive["recording"]["scenario_id"]!=config["scenario_id"]):
        raise ValueError("WP7 archive does not match the recorded visualization scenario")
    actors = archive["recording"]["seeds"]
    scenario = FleetScenario.from_config(archive,actors,meta["em_polarization"])
    stations = {key:read_json(paths[artifact]) for key,artifact in scenario.stations.items()}
    if stations!=run["stations"] or any(value["identities"]!=identities or value["status"]!="ok" for value in stations.values()):
        raise ValueError("WP7 RSU identity differs from the verified WP6 placement")
    if len(stations)==1 and read_json(files["wp7_rsu"])!=next(iter(stations.values())):
        raise ValueError("WP7 RSU file differs from its manifest")
    wanted = config.get("vehicles",list(actors))
    if not wanted or len(set(wanted))!=len(wanted) or not set(wanted)<=set(actors):
        raise ValueError("Choose distinct vehicle IDs from the recorded scenario")
    links = tuple(link for key in wanted for link in scenario.links if link.tx==key)
    if set(link.tx for link in links)!=set(wanted) or not {link.rx for link in links}<=stations.keys():
        raise ValueError("Each selected vehicle must have a link to a fixed station")
    poses = load_geometry(files["wp7_geometry"],frames,observations,actors,transform,meta)
    channels = load_channels(files["wp7_channels"],poses,stations)
    if len(channels)!=run["rows"] or [link.id for link in scenario.links]!=run["links"]:
        raise ValueError("Unexpected archived link inventory or number of rows")
    palette = Palette(**config.get("palette",{}))
    records = {link.id for link in links}
    rows = list(build_states(config["scenario_id"],frames,poses,stations,links,
                             [row for row in channels if row["link_id"] in records],run["rate_hz"],palette))
    if len({(r["world_id"],r["frame"],r["link_id"],r["model"]) for r in rows})!=len(frames)*len(links)*len(MODELS):
        raise ValueError("Incomplete model/link/frame product")
    return rows,frames,stations,palette,paths["scene"],transform.export,identities,archive


def main(args):
    started = time.perf_counter()
    config = read_json(args.config)
    rows,frames,stations,palette,scene,export_frame,identities,archive = prepare(config)
    if not args.interactive:
        import matplotlib
        matplotlib.use("Agg")
    from plot_link_visualization import ComparisonMap

    args.output.mkdir(parents=True,exist_ok=False)
    write_states(args.output/"visualization.csv",rows)
    cases = choose_cases(rows,config.get("preferred_vehicle"))
    view = ComparisonMap(rows,stations,palette,scene,export_frame,archive["rate_hz"],interactive=args.interactive)
    for name,pair in cases.items():
        view.set_frame(pair["sionna_rt"]["frame"])
        view.fig.savefig(args.output/f"{name}.png",dpi=145)
    write_manifest(args.output/"comparison_frames.json",cases)
    write_manifest(args.output/"run.json",dict(
        schema_version=1,scenario_id=config["scenario_id"],sources=config["sources"],
        wp7_artifacts=archive["artifacts"],identities=identities,frequency_hz=FREQUENCY_HZ,
        frame_step_s=FRAME_STEP_S,channel_rate_hz=archive["rate_hz"],frames=len(frames),
        first_frame=frames[0]["frame"],last_frame=frames[-1]["frame"],models=list(MODELS),rows=len(rows),
        palette=asdict(palette),stations=stations,vehicle_ids=list(dict.fromkeys(r["vehicle_id"] for r in rows)),
        statistics={model:{key:dict(Counter(r[key] for r in rows if r["model"]==model))
                           for key in ("color_class","timing","status")} for model in MODELS},
        wall_s=time.perf_counter()-started,checkpoints=len(cases),renderer="matplotlib",mesh_backend=view.backend,
        resource_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    if args.interactive:
        view.show()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--interactive",action="store_true",help="Show a synchronized frame slider and playback")
    main(parser.parse_args())
