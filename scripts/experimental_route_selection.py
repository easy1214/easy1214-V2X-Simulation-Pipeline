"""Plan bounded, forward-only diagnostic routes on CARLA's lane topology."""

from collections import defaultdict, deque


def lane_key(waypoint):
    return waypoint.road_id, waypoint.section_id, waypoint.lane_id


def forward_route(edges, start, goal, excluded=()):
    """Return a deterministic fewest-sections route, or None without a connection."""
    excluded = set(excluded)
    if (start[0], start[2]) in excluded or (goal[0], goal[2]) in excluded:
        return None
    successors = defaultdict(set)
    for source, target in edges:
        if (target[0], target[2]) not in excluded:
            successors[source].add(target)
    queue = deque([start])
    parents = {start: None}
    while queue:
        lane = queue.popleft()
        if lane == goal:
            path = []
            while lane is not None:
                path.append(lane)
                lane = parents[lane]
            return path[::-1]
        for target in sorted(successors[lane]):
            if target not in parents:
                parents[target] = lane
                queue.append(target)
    return None


def reached_goal(waypoint, goal):
    if waypoint is None or lane_key(waypoint) != lane_key(goal):
        return False
    return waypoint.s >= goal.s if goal.lane_id < 0 else waypoint.s <= goal.s


def plan_route(carla_map, start, goal, excluded=(), spacing=2.0):
    """Sample Driving lanes along the topology path. No lateral hops are inserted."""
    topology = carla_map.get_topology()
    edges = [(lane_key(a), lane_key(b)) for a, b in topology]
    lanes = forward_route(edges, lane_key(start), lane_key(goal), excluded)
    if lanes is None:
        raise ValueError(f"No forward route from {lane_key(start)} to {lane_key(goal)} with exclusions")
    if len(lanes) == 1 and reached_goal(start, goal):
        raise ValueError("Goal must be ahead of the start waypoint")
    samples = defaultdict(list)
    for wp in carla_map.generate_waypoints(spacing):
        key = lane_key(wp)
        if key in lanes and str(wp.lane_type) == "Driving":
            samples[key].append(wp)
    points = []
    for index,key in enumerate(lanes):
        points_on_lane = sorted(samples[key],key=lambda wp:wp.s,reverse=key[2]>0)
        if index == 0:
            points_on_lane = [wp for wp in points_on_lane if not reached_goal(start,wp)]
        if index == len(lanes)-1:
            points_on_lane = [wp for wp in points_on_lane if not reached_goal(wp,goal)]
        if not points_on_lane and index not in (0,len(lanes)-1):
            # A connecting lane can be shorter than the waypoint sampling interval.
            anchor = next((a for a,_ in topology if lane_key(a)==key),None)
            if anchor is None or str(anchor.lane_type) != "Driving":
                raise ValueError(f"No Driving waypoint on route segment {key}")
            points_on_lane = [anchor]
        points.extend(points_on_lane)
    points.append(goal)
    return lanes,points
