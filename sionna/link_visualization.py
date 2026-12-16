"""Frame-aligned display data for analytical and ray-traced path loss."""

from dataclasses import dataclass, field
import math
import re

from mobility_replay import FRAME_STEP_S, frame_label, sample_indices

MODELS = ("fspl", "sionna_rt")
DEFAULT_COLORS = {"green":"#17803d","orange":"#e78416","red":"#cc2f37","black":"#111111","gray":"#808895"}
GEOMETRY_STATES = {"missing_vehicle":"missing_endpoint","missing_endpoint":"missing_endpoint",
                   "invalid_pose":"invalid_input","invalid_input":"invalid_input","geometry_error":"geometry_error"}


@dataclass(frozen=True)
class Palette:
    green_max_db: float = 85.
    orange_max_db: float = 100.
    colors: dict = field(default_factory=lambda: DEFAULT_COLORS.copy())

    def __post_init__(self):
        if not (math.isfinite(self.green_max_db) and math.isfinite(self.orange_max_db)
                and self.green_max_db < self.orange_max_db):
            raise ValueError("Expected finite, increasing pathloss thresholds")
        if self.colors.keys() != DEFAULT_COLORS.keys() or not all(
                isinstance(value, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", value) for value in self.colors.values()):
            raise ValueError("All five colors must use six-digit RGB hex notation")

    def classify(self, status, value=None):
        if status == "no_paths":
            return "black"
        loss = finite_db(value)
        if status != "valid" or loss is None:
            return "gray"
        if loss <= self.green_max_db:
            return "green"
        return "orange" if loss <= self.orange_max_db else "red"


def finite_db(value):
    try:
        loss = float(value)
    except (ValueError,TypeError,OverflowError):
        return None
    return loss if math.isfinite(loss) else None


def geometry_status(*values):
    failures = [GEOMETRY_STATES.get(value,"invalid_geometry") for value in values if value != "ok"]
    if failures:
        return failures[0]
    return None


def model_value(model, source):
    if model not in MODELS:
        raise ValueError("Unsupported channel model")
    raw = source["status"]
    gate = geometry_status(source["geometry_tx"],source["geometry_rx"])
    if gate or raw in ("missing_endpoint","invalid_geometry","invalid_input","geometry_error"):
        return gate or raw, None
    if model == "sionna_rt" and raw == "no_paths":
        return "no_paths", None
    if model == "sionna_rt" and raw != "ok":
        return raw, None
    if raw not in ("ok","no_paths","solver_error","zero_gain"):
        return "invalid_input", None
    loss = finite_db(source.get("fspl_db" if model=="fspl" else "pathloss_db"))
    return ("valid",loss) if loss is not None else ("invalid_value",None)


def index_samples(channels, frames, links, stride):
    by_frame = {frame["frame"]:frame for frame in frames}
    by_link = {link.id:link for link in links}
    first = frames[0]["frame"]
    output = {}
    for row in channels:
        frame = by_frame.get(row["frame"])
        link = by_link.get(row["link_id"])
        key = (row["frame"],row["link_id"])
        if (frame is None or link is None or key in output or (row["frame"]-first)%stride
                or (row["tx_id"],row["rx_id"]) != (link.tx,link.rx)
                or frame["world_id"] != row["world_id"] or any(
                    not math.isclose(frame[name],row[name],rel_tol=0,abs_tol=1e-4)
                    for name in ("simulation_time_s","elapsed_s"))):
            raise ValueError(f"Unmatched, duplicate or off-grid channel row: {key}")
        output[key] = row
    return output


def build_states(scenario_id, frames, poses, stations, links, channels, rate_hz, palette):
    """Emit the full model/link/frame product. Any hold expires at the next grid point."""
    if not frames or not links or len({link.id for link in links}) != len(links):
        raise ValueError("Expected nonempty frames and unique links")
    first = frames[0]["frame"]
    if any(f["frame"] != first+i or f["world_id"] != frames[0]["world_id"] for i,f in enumerate(frames)):
        raise ValueError("Display frames must be contiguous and in one world")
    stride = sample_indices(len(frames),rate_hz).step
    index = index_samples(channels,frames,links,stride)
    last = {}
    for frame in frames:
        frame_id = frame["frame"]
        expected = frame_id - (frame_id-first)%stride
        for link in links:
            station = stations.get(link.rx)
            receiver = poses.get((frame_id,link.rx),{"geometry":"missing_vehicle"}) if station is None else None
            pose = poses.get((frame_id,link.tx),{"geometry":"missing_vehicle"})
            start = index.get((frame_id,link.id))
            if start is not None:
                last[link.id] = start
            source = last.get(link.id)
            source_id = source["frame"] if source is not None else None
            age = None if source_id is None else frame_id-source_id
            if age is not None and age<stride:
                timing = "sampled" if age==0 else "held"
            else:
                timing = "stale" if source_id is not None and frame_id!=expected else "missing_sample"
            gate = (geometry_status(pose["geometry"],receiver["geometry"]) if receiver is not None
                    else geometry_status(pose["geometry"]))
            for model in MODELS:
                if gate:
                    status,value = gate,None
                elif timing in ("stale","missing_sample"):
                    status,value = timing,None
                else:
                    status,value = model_value(model,source)
                color = palette.classify(status,value)
                row = dict(**frame_label(frame),scenario_id=scenario_id,vehicle_id=link.tx,
                           actor_id=pose.get("actor_id"),rsu_id=link.rx if station else None,link_id=link.id,model=model,
                           position_carla_m=pose.get("position_carla_m"),orientation_carla_deg=pose.get("orientation_carla_deg"),
                           position_sionna_m=pose.get("position_sionna_m"),antenna_sionna_m=pose.get("antenna_sionna_m"),
                           heading_local_en=pose.get("heading_local_en"),geometry_status=pose["geometry"],
                           rsu_ground_carla_m=station["ground_carla_road_equivalent"] if station else None,
                           rsu_antenna_carla_m=station["antenna_carla_road_equivalent"] if station else None,
                           rsu_ground_sionna_m=station["ground"] if station else None,
                           rsu_antenna_sionna_m=station["antenna"] if station else None,
                           expected_channel_frame=expected,source_channel_frame=source_id,
                           source_status=None if source is None else source["status"],
                           source_connection=None if source is None else source.get("connection"),
                           age_frames=age,age_s=None if age is None else age*FRAME_STEP_S,
                           timing=timing,status=status,pathloss_db=value,color_class=color,color_hex=palette.colors[color])
                if receiver is not None:
                    row.update(receiver_id=link.rx,receiver_actor_id=receiver.get("actor_id"),
                               receiver_position_sionna_m=receiver.get("position_sionna_m"))
                yield row
