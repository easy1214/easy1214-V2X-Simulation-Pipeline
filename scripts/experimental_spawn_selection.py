"""Directed graph assessment for the standalone stochastic navigation experiment."""

from collections import Counter, deque
import random

from experimental_map_validation import PROBLEM, WARNING, allowed_edges, edge_id, split_lane


def adjacency(lanes, edges):
    forward = {lane: [] for lane in lanes}
    reverse = {lane: [] for lane in lanes}
    for edge in edges.values():
        u, v = edge["source"], edge["target"]
        forward[u].append(v)
        reverse[v].append(u)
    return forward, reverse


def closure(start, forward):
    seen = {start}
    pending = [start]
    while pending:
        for successor in forward[pending.pop()]:
            if successor not in seen:
                seen.add(successor)
                pending.append(successor)
    return seen


def strong_components(forward, reverse):
    """Iterative Kosaraju, including isolated sections."""
    seen = set()
    order = []
    for node in forward:
        if node in seen:
            continue
        seen.add(node)
        stack = [(node, iter(forward[node]))]
        while stack:
            parent, successors = stack[-1]
            child = next(successors, None)
            if child is None:
                order.append(parent)
                stack.pop()
            elif child not in seen:
                seen.add(child)
                stack.append((child, iter(forward[child])))

    pending = set(forward)
    components = []
    for node in reversed(order):
        if node not in pending:
            continue
        pending.remove(node)
        component = [node]
        stack = [node]
        while stack:
            for parent in reverse[stack.pop()]:
                if parent in pending:
                    pending.remove(parent)
                    component.append(parent)
                    stack.append(parent)
        components.append(sorted(component))
    return sorted(components, key=lambda group: (-len(group), group[0]))


def finite_distance_before_sink(forward, reverse, lengths):
    """Longest station distance before entering a sink. Missing means cycle reachable."""
    remaining = {lane: len(successors) for lane, successors in forward.items()}
    distance = {lane: 0.0 for lane, count in remaining.items() if not count}
    queue = deque(distance)
    while queue:
        for parent in reverse[queue.popleft()]:
            remaining[parent] -= 1
            if remaining[parent] == 0:
                distance[parent] = lengths[parent] + max(distance[child] for child in forward[parent])
                queue.append(parent)
    return distance


def assess_network(lanes, edges, min_capacity_m, reference=None):
    """Compare policies and evaluate one near-entry spawn station per suitable section."""
    lengths = {key: data["end_s"] - data["start_s"] for key, data in lanes.items()}
    networks = {}
    starts = {}
    baseline_reach = set()
    for mode in ("baseline", "exploration", "conservative"):
        policy = allowed_edges(edges, mode)
        forward, reverse = adjacency(lanes, policy)
        components = strong_components(forward, reverse)
        component_size = {lane: len(group) for group in components for lane in group}
        finite = finite_distance_before_sink(forward, reverse, lengths)
        network = {
            "edge_count": len(policy),
            "strong_components": components,
            "sinks": sorted(lane for lane, successors in forward.items() if not successors),
            "branch_sections": sum(len(successors) > 1 for successors in forward.values()),
            "finite_distance_before_sink_m": finite,
            "sections_reaching_cycle": len(lanes) - len(finite),
        }
        networks[mode] = network
        if reference:
            reached = closure(reference, forward)
            if mode == "baseline":
                baseline_reach = reached
            network["reference"] = {
                "start": reference,
                "reachable": sorted(reached),
                "lost_from_baseline": sorted(baseline_reach - reached),
                "reachable_station_length_m": sum(lengths[key] for key in sorted(reached)),
                "reachable_sinks": sorted(set(network["sinks"]) & reached),
                "reachable_edges": sum(len(forward[key]) for key in reached),
            }
        if mode != "exploration":
            continue
        for key, lane in sorted(lanes.items()):
            if not lane["spawn_candidate"]:
                continue
            road, _, lane_number = split_lane(key)
            inset = min(10.0, lengths[key] / 2)
            station = lane["start_s"] + inset if lane_number < 0 else lane["end_s"] - inset
            capacity = max(0.0, finite[key] - inset) if key in finite else None
            reached = sorted(closure(key, forward))
            traversable = [policy[edge_id(u, v)] for u in reached for v in forward[u]]
            statuses = Counter(edge["status"] for edge in traversable)
            immediate = [policy[edge_id(key, v)] for v in forward[key]]
            local_flags = sum(bool(edge["geometric_flags"]) for edge in immediate)
            geometry_warning = lane["geometry_status"] == WARNING
            alternatives = sum(len(forward[node]) > 1 for node in reached)
            blocked = sorted(e for e, item in edges.items()
                             if item["source"] == key and item["status"] == PROBLEM)
            # Favor choices and cycles, but every eligible candidate has positive weight.
            weight = ((1 + int(capacity is None) + min(alternatives, 8) / 8)
                      / (1 + geometry_warning + local_flags + len(blocked)))
            starts[key] = {
                "spawn": [road, lane_number, station],
                "reachable_sections": len(reached),
                "reachable_edges": len(traversable),
                "reachable_station_length_m": sum(lengths[node] for node in reached),
                "reachable_statuses": dict(sorted(statuses.items())),
                "branch_sections": alternatives,
                "own_component_size": component_size[key],
                "finite_distance_before_sink_m": capacity,
                "immediate_successors": sorted(forward[key]),
                "blocked_successors": blocked,
                "local_geometry_warning": geometry_warning,
                "flagged_immediate_edges": local_flags,
                "eligible": bool(forward[key]) and (capacity is None or capacity >= min_capacity_m),
                "weight": weight,
            }
    return {"minimum_capacity_m": min_capacity_m, "policies": networks, "candidates": starts,
            "excluded_experimental_edges": sorted(set(edges) - set(allowed_edges(edges, "exploration")))}


def choose_spawn(candidates, seed):
    eligible = [key for key, candidate in sorted(candidates.items()) if candidate["eligible"]]
    if not eligible:
        return None
    return random.Random(seed).choices(eligible, weights=[candidates[key]["weight"] for key in eligible])[0]


def assess_navigation(summary, duration, step, min_distance):
    """Keep distinct observations even when more than one makes a trial unsuccessful."""
    failures = []
    for failed, reason in (
        (summary["status"] != "completed", "execution_error"),
        (summary["fall"], "fall"),
        (summary["collisions"], "collision"),
        (summary["stuck"], "stalled"),
        (summary["finish_reason"] == "no_allowed_continuation", "no_allowed_continuation"),
        (summary["excluded_entries"], "excluded_entry"),
        (summary["invalid_frames"], "invalid_frames"),
        (summary["duration_s"] + step + 1e-6 < duration, "premature_end"),
        (summary["distance_before_fall_m"] < min_distance, "insufficient_distance"),
        (not summary["observed_transitions"], "no_observed_continuation"),
    ):
        if failed:
            failures.append(reason)
    return {"success": not failures, "reasons": failures}
