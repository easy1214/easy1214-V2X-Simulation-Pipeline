"""Record a bounded, single-vehicle CARLA map diagnosis on a dedicated server."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import queue
import random
import sys
import tempfile
import time

from map_manifest import CARLA_PARAMETERS, write_manifest
from experimental_route_selection import plan_route, reached_goal


def xyz(vector):
    return [vector.x, vector.y, vector.z]


def relative_position(position, center, yaw_degrees):
    """Signed horizontal offset to waypoint right and vertical offset to waypoint."""
    if center is None:
        return None, None
    yaw = math.radians(yaw_degrees)
    dx, dy, dz = (p - c for p, c in zip(position, center, strict=True))
    return -math.sin(yaw) * dx + math.cos(yaw) * dy, dz


class FallDetector:
    def __init__(self, min_drop=0.75, min_downward_speed=1.0, required_frames=3):
        self.min_drop = min_drop
        self.min_downward_speed = min_downward_speed
        self.required_frames = required_frames
        self.consecutive = 0

    def observe(self, relative_height, vertical_speed):
        available = (relative_height is not None and vertical_speed is not None
                     and math.isfinite(relative_height) and math.isfinite(vertical_speed))
        if not available or relative_height > -self.min_drop or vertical_speed > -self.min_downward_speed:
            self.consecutive = 0
            return "normal" if available else "unassessable"
        self.consecutive += 1
        if self.consecutive == self.required_frames:
            return "fall_detected"
        return "fall_candidate" if self.consecutive < self.required_frames else "falling"


def waypoint_data(wp):
    if wp is None:
        return None
    return dict(road_id=wp.road_id, section_id=wp.section_id, lane_id=wp.lane_id,
                s=wp.s, position=xyz(wp.transform.location), yaw=wp.transform.rotation.yaw,
                width=wp.lane_width, junction=wp.is_junction, lane_type=str(wp.lane_type))


def write_row(stream, data):
    stream.write(json.dumps(data, allow_nan=False) + "\n")
    stream.flush()


def wait_for_world(carla, host, port, seconds):
    end = time.monotonic() + seconds
    last_error = "no RPC completed"
    while time.monotonic() < end:
        client = carla.Client(host, port, 2)
        client.set_timeout(2.0)
        try:
            world = client.get_world()
            world.get_map()
            return client, world
        except RuntimeError as error:
            last_error = str(error)
            time.sleep(2)
    raise RuntimeError(f"CARLA world did not become ready in {seconds}s: {last_error}")


def surface_sample(carla, world, point):
    top = carla.Location(x=point[0], y=point[1], z=point[2] + 3.0)
    bottom = carla.Location(x=point[0], y=point[1], z=point[2] - 3.0)
    try:
        hits = world.cast_ray(top, bottom)
    except (AttributeError, RuntimeError) as error:
        return {"point": point, "hits": None, "error": str(error)}
    return {"point": point, "hits": [
        {"position": xyz(hit.location), "label": str(hit.label)} for hit in hits
    ]}


def lane_samples(carla, world, wp, actual_xy):
    if wp is None:
        return {}
    x, y, z = xyz(wp.transform.location)
    yaw = math.radians(wp.transform.rotation.yaw)
    half = wp.lane_width / 2
    rx, ry = -math.sin(yaw), math.cos(yaw)
    points = {"center": [x, y, z], "left_edge": [x-half*rx, y-half*ry, z],
              "right_edge": [x+half*rx, y+half*ry, z], "vehicle_xy": [*actual_xy, z]}
    return {name: surface_sample(carla, world, point) for name, point in points.items()}


def fixed_route(wp, distance, spacing=4.0):
    route = []
    visited = set()
    for _ in range(math.ceil(distance / spacing)):
        options = wp.next(spacing)
        if not options:
            break
        wp = min(options, key=lambda x: (x.road_id, x.section_id, x.lane_id, x.s))
        key = (wp.road_id, wp.section_id, wp.lane_id, round(wp.s, 3))
        if key in visited:
            break
        visited.add(key)
        route.append(wp.transform.location)
    return route


class PathDriver:
    """Follow a sampled XY path using steering, throttle and brake only."""

    def __init__(self, path, target_speed, lookahead=1.5, wheelbase=2.875):
        self.path = path
        self.target_speed = target_speed
        self.lookahead = lookahead
        self.wheelbase = wheelbase
        self.index = 0

    def command(self, position, yaw_degrees, speed):
        xy = position[:2]
        stop = min(self.index + 16, len(self.path))
        self.index = min(range(self.index, stop), key=lambda i: math.dist(xy, self.path[i]))
        target_index = self.index
        remaining = self.lookahead
        while target_index < len(self.path) - 1 and remaining > 0:
            remaining -= math.dist(self.path[target_index], self.path[target_index+1])
            target_index += 1
        target = self.path[target_index]
        dx, dy = target[0]-xy[0], target[1]-xy[1]
        heading_error = math.atan2(dy, dx) - math.radians(yaw_degrees)
        curvature = 2 * math.sin(heading_error) / max(math.hypot(dx, dy), 0.5)
        steer = math.atan(self.wheelbase * curvature) / math.radians(50)
        goal_reached = (target_index == len(self.path)-1 and math.hypot(dx,dy) < 0.7)
        speed_error = (0.0 if goal_reached else self.target_speed) - speed
        return dict(steer=max(-1.0, min(1.0, steer)),
                    throttle=min(0.55, max(0.0, 0.35*speed_error)),
                    brake=min(1.0, max(0.0, -0.5*speed_error)))


def scan_surface(carla, world, bounds, stream):
    xmin, xmax, ymin, ymax, z, spacing = bounds
    for ix in range(math.floor((xmax-xmin)/spacing + 1e-8) + 1):
        for iy in range(math.floor((ymax-ymin)/spacing + 1e-8) + 1):
            write_row(stream, surface_sample(carla, world, [xmin+ix*spacing, ymin+iy*spacing, z]))


def wheel_angles(carla, actor):
    try:
        locations = carla.VehicleWheelLocation
        return [actor.get_wheel_steer_angle(wheel) for wheel in (locations.FL_Wheel, locations.FR_Wheel)]
    except (AttributeError, RuntimeError):
        return None


def record_drive(carla, world, carla_map, args, folder, report, *, routing=None):
    previous_settings = world.get_settings()
    if previous_settings.synchronous_mode or world.get_actors().filter("vehicle.*"):
        raise RuntimeError("Diagnosis requires an exclusive asynchronous world without vehicles")
    previous_weather = world.get_weather()
    tm = None
    actor = sensor = None
    collision_queue = queue.SimpleQueue()
    collision_stream = ((folder / "collisions.jsonl").open("x")
                        if getattr(args, "stream_collisions", False) else None)
    if collision_stream is not None:
        report["collision_events"] = 0

    def drain_collisions(stream):
        while not collision_queue.empty():
            write_row(stream, collision_queue.get_nowait())
            report["collision_events"] += 1

    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = args.step
        world.apply_settings(settings)
        world.set_weather(carla.WeatherParameters.ClearNoon)
        if args.path_json is None:
            tm = args.client.get_trafficmanager(args.tm_port)
            tm.set_synchronous_mode(True)
            tm.set_random_device_seed(args.seed)
        random.seed(args.seed)
        blueprints = world.get_blueprint_library()
        blueprint = blueprints.find(args.vehicle)
        blueprint.set_attribute("role_name", "map_diagnosis")
        if args.spawn_lane is not None:
            start = carla_map.get_waypoint_xodr(*args.spawn_lane)
            if start is None or str(start.lane_type) != "Driving":
                raise ValueError("No Driving waypoint at --spawn-lane")
            transform = start.transform
            transform.location.z += 0.35
        elif args.start is not None:
            start = carla_map.get_waypoint(carla.Location(*args.start), lane_type=carla.LaneType.Driving)
            if start is None:
                raise RuntimeError("No driving waypoint for the requested start position")
            transform = start.transform
            transform.location.z += 0.35
        else:
            transform = carla_map.get_spawn_points()[args.spawn_index]
            start = carla_map.get_waypoint(transform.location, lane_type=carla.LaneType.Driving)
        if start is None:
            raise RuntimeError("No driving waypoint for the selected spawn")
        goal = carla_map.get_waypoint_xodr(*args.goal) if args.goal else None
        if args.goal and (goal is None or str(goal.lane_type) != "Driving"):
            raise ValueError("No Driving waypoint at --goal")
        if goal:
            report["goal"] = waypoint_data(goal)
            report["goal_reached"] = None
        if args.plan_goal:
            lanes, waypoints = plan_route(carla_map, start, goal, args.avoid)
            report["planned_lanes"] = lanes
            route = [wp.transform.location for wp in waypoints]
        else:
            route = fixed_route(start, args.route_distance) if args.path_json is None and routing is None else []
        driver = PathDriver(args.path_xy, args.target_speed) if args.path_json else None
        if args.raster:
            with (folder / "raster.jsonl").open("w") as raster:
                scan_surface(carla, world, args.raster, raster)
        report.update(start_transform={"position": xyz(transform.location),
                                       "rotation": [transform.rotation.pitch, transform.rotation.yaw,
                                                    transform.rotation.roll]},
                      initial_waypoint=waypoint_data(start),
                      route=args.path_xy if driver else [xyz(p) for p in route],
                      route_status="manual_xy" if driver else "fixed_prefix" if route else "no_forward_waypoint",
                      manual_driver={"target_speed_m_s": driver.target_speed, "lookahead_m": driver.lookahead,
                                     "wheelbase_m": driver.wheelbase, "steer_scale_deg": 50} if driver else None,
                      actor_type=blueprint.id,
                      geometry_probes=[surface_sample(carla, world, p) for p in args.probe])
        if routing is not None and not routing.prepare(start, report):
            return
        actor = world.spawn_actor(blueprint, transform)
        physics = actor.get_physics_control()
        report["vehicle_geometry"] = {
            "bounds_extent_m": xyz(actor.bounding_box.extent),
            "bounds_center_m": xyz(actor.bounding_box.location),
            "wheels": [{"position_api": xyz(wheel.position), "max_steer_deg": wheel.max_steer_angle}
                       for wheel in physics.wheels],
        }
        sensor = world.spawn_actor(blueprints.find("sensor.other.collision"), carla.Transform(),
                                   attach_to=actor)
        sensor.listen(lambda event: collision_queue.put({
            "frame": event.frame, "simulation_time_s": event.timestamp,
            "other_actor_id": event.other_actor.id, "other_actor_type": event.other_actor.type_id,
            "normal_impulse": xyz(event.normal_impulse),
        }))
        if tm is not None:
            actor.set_autopilot(True, tm.get_port())
            tm.auto_lane_change(actor, False)
            if args.tm_target_kmh is not None:
                tm.set_desired_speed(actor, args.tm_target_kmh)
            if routing is not None:
                routing.begin(tm, actor)
            elif args.tm_turn:
                tm.set_route(actor, args.tm_turn)
            elif route:
                tm.set_path(actor, route)
        detector = FallDetector(args.min_drop, args.min_downward_speed, args.fall_frames)
        last_road_z = None
        first_time = None
        ticks = math.ceil(args.seconds / args.step)
        post_ticks = math.ceil(args.post_fall_seconds / args.step)
        found_tick = None
        with (folder / "frames.jsonl").open("w") as stream:
            for index in range(ticks + post_ticks):
                if getattr(args, "hard_duration_limit", False) and index >= ticks:
                    break
                last_fall_tick = (found_tick+post_ticks if getattr(args, "limit_post_fall", False)
                                  and found_tick is not None else None)
                if (found_tick is None and index >= ticks
                        or last_fall_tick is not None and index > last_fall_tick
                        or found_tick is not None and index > max(ticks-1, found_tick+post_ticks)):
                    break
                frame = world.tick(10.0)
                snap = world.get_snapshot()
                if snap.frame != frame:
                    raise RuntimeError(f"Snapshot {snap.frame} differs from tick frame {frame}")
                if first_time is None:
                    first_time = snap.timestamp.elapsed_seconds
                state = snap.find(actor.id)
                row = dict(frame=frame, simulation_time_s=snap.timestamp.elapsed_seconds,
                           elapsed_s=snap.timestamp.elapsed_seconds-first_time, actor_id=actor.id,
                           actor_type=actor.type_id, position=None, orientation_deg=None, velocity=None,
                           speed_m_s=None, vertical_speed_m_s=None, exact_driving=None,
                           projected_driving=None, reference_waypoint=None, reference_source=None,
                           lateral_offset_m=None, road_relative_height_m=None, control=None, raycasts=None)
                transform = state.get_transform() if state is not None else None
                position = xyz(transform.location) if transform is not None else None
                velocity = xyz(state.get_velocity()) if state is not None else None
                exact = None
                if state is None or not all(math.isfinite(x) for x in position + velocity):
                    row["status"] = "actor_missing" if state is None else "invalid_kinematics"
                    detector.observe(None, None)
                else:
                    exact = carla_map.get_waypoint(transform.location, False, carla.LaneType.Driving)
                    projected = carla_map.get_waypoint(transform.location, True, carla.LaneType.Driving)
                    reference = exact or projected
                    source = "exact" if exact else "projected" if projected else None
                    if reference is None and last_road_z is not None:
                        reference = carla_map.get_waypoint(
                            carla.Location(x=position[0], y=position[1], z=last_road_z),
                            True, carla.LaneType.Driving,
                        )
                        if reference:
                            source = "projection_at_previous_road_height"
                    ref = waypoint_data(reference)
                    if ref is not None:
                        last_road_z = ref["position"][2]
                    offset, height = relative_position(
                        position, ref["position"] if ref else None, ref["yaw"] if ref else 0.0)
                    status = detector.observe(height, velocity[2])
                    if status == "fall_detected" and found_tick is None:
                        found_tick = index
                        report["first_fall"] = {"frame": frame, "elapsed_s": row["elapsed_s"],
                                                "position": position, "reference_waypoint": ref}
                    control = actor.get_control()
                    next_command = None
                    if driver:
                        next_command = driver.command(position, transform.rotation.yaw, math.hypot(*velocity[:2]))
                        actor.apply_control(carla.VehicleControl(**next_command))
                    row.update(next_control=next_command, path_index=driver.index if driver else None,
                               position=position, orientation_deg=[transform.rotation.pitch,
                               transform.rotation.yaw, transform.rotation.roll], velocity=velocity,
                               speed_m_s=math.hypot(*velocity), vertical_speed_m_s=velocity[2],
                               exact_driving=waypoint_data(exact),
                               projected_driving=waypoint_data(projected), reference_waypoint=ref,
                               reference_source=source, lateral_offset_m=offset,
                               road_relative_height_m=height, status=status,
                               control={"steer_normalized": control.steer,
                                        "front_wheel_angles_deg": wheel_angles(carla, actor),
                                        "throttle": control.throttle,
                                        "brake": control.brake},
                               raycasts=(lane_samples(carla, world, reference, position[:2])
                                         if index % getattr(args, "raycast_stride", 1) == 0 else None))
                write_row(stream, row)
                if collision_stream is not None:
                    drain_collisions(collision_stream)
                report["frames"] = index + 1
                if routing is not None:
                    routing.observe(exact, row)
                    if report.get("navigation_finish"):
                        break
                if goal and reached_goal(exact, goal):
                    report["goal_reached"] = {"frame": frame, "elapsed_s": row["elapsed_s"],
                                              "waypoint": row["exact_driving"]}
                    break
    finally:
        try:
            if sensor is not None:
                try:
                    sensor.stop()
                finally:
                    sensor.destroy()
            if collision_stream is not None:
                drain_collisions(collision_stream)
            else:
                with (folder / "collisions.jsonl").open("w") as stream:
                    report["collision_events"] = 0
                    drain_collisions(stream)
        finally:
            if collision_stream is not None:
                collision_stream.close()
            try:
                if actor is not None and actor.is_alive:
                    try:
                        if tm is not None:
                            actor.set_autopilot(False, tm.get_port())
                    finally:
                        actor.destroy()
            finally:
                try:
                    if tm is not None:
                        try:
                            tm.set_synchronous_mode(False)
                        finally:
                            if getattr(args, "shutdown_tm_after_run", False):
                                tm.shut_down()
                finally:
                    try:
                        world.set_weather(previous_weather)
                    finally:
                        world.apply_settings(previous_settings)


def waypoint_argument(args, name):
    values = getattr(args, name)
    if values is None:
        return
    road, lane, station = values
    try:
        result = (int(road), int(lane), float(station))
    except ValueError as error:
        raise ValueError(f"{name} requires ROAD LANE S") from error
    if not math.isfinite(result[2]) or result[2] < 0 or result[1] == 0:
        raise ValueError(f"invalid station or lane in {name}")
    setattr(args, name, result)


def excluded_lane(value):
    try:
        road, lane = value.split(":")
        return int(road), int(lane)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected ROAD:LANE") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    maps = parser.add_mutually_exclusive_group(required=True)
    maps.add_argument("--town")
    maps.add_argument("--xodr", type=Path)
    spawn = parser.add_mutually_exclusive_group()
    spawn.add_argument("--spawn-index", type=int, default=0)
    spawn.add_argument("--start", nargs=3, type=float, metavar=("X", "Y", "Z"))
    spawn.add_argument("--spawn-lane", nargs=3, metavar=("ROAD", "LANE", "S"))
    parser.add_argument("--goal", nargs=3, metavar=("ROAD", "LANE", "S"))
    parser.add_argument("--plan-goal", action="store_true", help="Plan a forward topology path to --goal")
    parser.add_argument("--avoid", action="append", type=excluded_lane, default=[],
                        help="Omit ROAD:LANE from the topology plan")
    parser.add_argument("--tm-turn", action="append", choices=("Left", "Right", "Straight"),
                        help="Use a Traffic Manager route instruction instead of a location path")
    parser.add_argument("--probe", action="append", nargs=3, type=float, default=[])
    parser.add_argument("--raster", nargs=6, type=float,
                        metavar=("XMIN", "XMAX", "YMIN", "YMAX", "Z", "STEP"))
    parser.add_argument("--path-json", type=Path, help="Track a JSON array of XY points with manual control")
    parser.add_argument("--tm-target-kmh", type=float, help="Override the Traffic Manager target speed")
    parser.add_argument("--target-speed", type=float, default=2.0, help="Manual target speed [m/s]")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--tm-port", type=int, default=8017)
    parser.add_argument("--ready-timeout", type=float, default=90)
    parser.add_argument("--vehicle", default="vehicle.tesla.model3")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--seconds", type=float, default=16)
    parser.add_argument("--route-distance", type=float, default=160)
    parser.add_argument("--post-fall-seconds", type=float, default=2)
    parser.add_argument("--min-drop", type=float, default=0.75)
    parser.add_argument("--min-downward-speed", type=float, default=1.0)
    parser.add_argument("--fall-frames", type=int, default=3)
    args = parser.parse_args()
    try:
        for name in ("spawn_lane", "goal"):
            waypoint_argument(args, name)
    except ValueError as error:
        parser.error(str(error))
    if args.plan_goal and (not args.goal or args.path_json or args.tm_turn):
        parser.error("--plan-goal needs --goal and uses Traffic Manager set_path")
    if args.avoid and not args.plan_goal:
        parser.error("--avoid requires --plan-goal")
    if args.tm_turn and args.path_json:
        parser.error("--tm-turn cannot be used with --path-json")
    positive = (args.step, args.seconds, args.ready_timeout, args.route_distance,
                args.post_fall_seconds, args.min_drop, args.min_downward_speed)
    if (not all(math.isfinite(x) and x > 0 for x in positive) or not 0.01 <= args.step <= 0.1
            or args.fall_frames < 1 or args.spawn_index < 0):
        parser.error("invalid timing, spawn index or fall threshold")
    if args.tm_target_kmh is not None and (
        args.path_json or not math.isfinite(args.tm_target_kmh) or args.tm_target_kmh <= 0
    ):
        parser.error("--tm-target-kmh requires Traffic Manager and a positive finite speed")
    if args.raster:
        xmin, xmax, ymin, ymax, z, spacing = args.raster
        if (not all(math.isfinite(value) for value in args.raster) or spacing <= 0
                or xmin >= xmax or ymin >= ymax
                or (1+(xmax-xmin)/spacing)*(1+(ymax-ymin)/spacing) > 10000):
            parser.error("invalid raster bounds or more than 10000 cells")
    if args.path_json:
        try:
            path = json.loads(args.path_json.read_text())
            valid_path = isinstance(path, list) and len(path) >= 2 and all(
                isinstance(point, list) and len(point) == 2 and
                all(isinstance(value, (float, int)) and math.isfinite(value) for value in point)
                for point in path)
        except (ValueError, OSError) as error:
            parser.error(f"Cannot read XY path: {error}")
        if not valid_path or not math.isfinite(args.target_speed) or args.target_speed <= 0:
            parser.error("Need at least two finite XY points and positive target speed")
        args.path_xy = path
    import carla

    args.results.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="wp2_drive_", dir=args.results)).resolve()
    print(f"Result dir: {folder}", flush=True)
    config = {key: value for key, value in vars(args).items() if key != "path_xy"}
    config.update(results=str(args.results), xodr=str(args.xodr.resolve()) if args.xodr else None,
                  path_json=str(args.path_json.resolve()) if args.path_json else None,
                  controller="manual_path" if args.path_json else "traffic_manager",
                  weather="ClearNoon", recovery=False, lane_changes=False, tick_clients=1)
    report = {"configuration": config, "stage": "readiness", "status": "in_progress",
              "frames": 0, "first_fall": None}
    manifest_path = folder / "diagnosis.json"
    write_manifest(manifest_path, report)
    try:
        client, world = wait_for_world(carla, args.host, args.port, args.ready_timeout)
        args.client = client
        client.set_timeout(60.0)
        report.update(stage="load_map", server_version=client.get_server_version(),
                      client_version=client.get_client_version())
        if args.xodr:
            data = args.xodr.read_bytes()
            parameters = carla.OpendriveGenerationParameters(**CARLA_PARAMETERS)
            report.update(submitted_sha256=hashlib.sha256(data).hexdigest(), generation_parameters={
                **CARLA_PARAMETERS,
                "enable_pedestrian_navigation": getattr(parameters, "enable_pedestrian_navigation", None),
            })
            write_manifest(manifest_path, report)
            world = client.generate_opendrive_world(data.decode("utf-8"), parameters)
        elif world.get_map().name.split("/")[-1] != args.town:
            world = client.load_world(args.town)
        carla_map = world.get_map()
        readback = carla_map.to_opendrive().encode()
        report.update(stage="drive", loaded_map=carla_map.name,
                      readback_sha256=hashlib.sha256(readback).hexdigest(),
                      spawn_point_count=len(carla_map.get_spawn_points()))
        write_manifest(manifest_path, report)
        record_drive(carla, world, carla_map, args, folder, report)
        report.update(stage="complete", status="completed")
    except (RuntimeError, OSError, ValueError, IndexError) as error:
        report.update(status="failed", error=str(error))
        print(f"Diagnosis failed during {report['stage']}: {error}", file=sys.stderr)
        return 1
    finally:
        write_manifest(manifest_path, report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
