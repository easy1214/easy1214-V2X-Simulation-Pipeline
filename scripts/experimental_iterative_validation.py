"""Evidence and stopping rules for bounded single-vehicle validation."""

from collections import Counter
import hashlib
import math
import struct

from experimental_map_validation import PROBLEM, classification, edge_id, lane_id


def fall_attribution(summary, rows, edges):
    """Use uninterrupted exact labels near the onset. Projection gives context only."""
    fall = summary["fall"]
    if not fall:
        return {"decision": "no_fall", "candidates": []}
    onset = min(t for t in (fall["elapsed_s"], summary["lane_loss_s"],
                            summary["deviation_s"]) if t is not None)
    if onset < fall["elapsed_s"] - 4:
        onset = fall["elapsed_s"]
    changes = []
    for a0, a, b, b1 in zip(rows, rows[1:], rows[2:], rows[3:]):
        if not onset - 4 <= b["elapsed_s"] <= onset:
            continue
        if not all(y["frame"] == x["frame"] + 1 for x, y in ((a0, a), (a, b), (b, b1))):
            continue
        src, dst = lane_id(a["exact_driving"]), lane_id(b["exact_driving"])
        if src and dst and src != dst and src == lane_id(a0["exact_driving"]) and dst == lane_id(b1["exact_driving"]):
            key = edge_id(src, dst)
            changes.append({"edge": key, "time_s": b["elapsed_s"], "in_graph": key in edges,
                            "geometric_flags": edges.get(key, {}).get("geometric_flags", [])})
    compatible = [change for change in changes if change["in_graph"]]
    near = [change for change in compatible if onset - change["time_s"] <= 1.5]
    missing = any(row["position"] is None for row in rows
                  if onset - 1.5 <= row["elapsed_s"] <= fall["elapsed_s"])
    technical = summary["status"] != "completed"
    isolated = (not technical and not missing and not summary["collisions"] and len(near) == 1
                and all(change["in_graph"] for change in changes)
                and summary["deviation_s"] is not None
                and fall["elapsed_s"] - near[0]["time_s"] <= 4)
    reference = lane_id(fall["reference_waypoint"])
    last_exact = next((lane_id(row["exact_driving"]) for row in reversed(rows)
                       if row["elapsed_s"] <= onset and row["exact_driving"]), None)
    return {"decision": "isolated_transition" if isolated else "inconclusive",
            "candidate_edge": near[0]["edge"] if isolated else None,
            "projected_reference": reference, "last_exact_lane": last_exact, "onset_s": onset,
            "invalid_pre_fall": missing, "technical_failure": technical,
            "collision_alternative": bool(summary["collisions"]), "candidates": changes}


def update_edges(edges, diagnosis, conditions, summary):
    key = diagnosis.get("candidate_edge")
    if diagnosis["decision"] != "isolated_transition" or summary["status"] != "completed":
        return None
    edge = edges[key]
    previous = edge["status"]
    if any(item["conditions"].get("iteration_id") == conditions["iteration_id"]
           for item in edge["observations"]):
        return None
    edge["observations"].append({
        "conditions": conditions, "attribution": "isolated_pending_repeat",
        "entry_times_s": [c["time_s"] for c in diagnosis["candidates"] if c["edge"] == key],
        "failure": True, "success": False, "metrics": summary,
    })
    matching = [item for item in edge["observations"] if item["conditions"].get("repeat_group")
                == conditions["repeat_group"] and item["failure"]]
    if len(matching) >= 2:
        for item in matching:
            item["attribution"] = "local_transition_observed"
    edge["status"] = classification(edge)
    return {"edge": key, "before": previous, "after": edge["status"]}


def network_snapshot(assessment):
    candidates = assessment["candidates"]
    eligible = {key: value for key, value in candidates.items() if value["eligible"]}
    policy = assessment["policies"]["exploration"]
    return {
        "excluded": assessment["excluded_experimental_edges"],
        "allowed_edges": policy["edge_count"],
        "eligible_starts": sorted(eligible),
        "reach_from_start": {key: value["reachable_sections"] for key, value in eligible.items()},
        "branch_sections": policy["branch_sections"],
        "sections_reaching_cycle": policy["sections_reaching_cycle"],
        "largest_component": max(map(len, policy["strong_components"]), default=0),
    }


def stop_reason(network, *, min_starts, min_reach, min_branches):
    if not network["eligible_starts"]:
        return "no_eligible_spawn"
    if (len(network["eligible_starts"]) < min_starts
            or max(network["reach_from_start"].values(), default=0) < min_reach
            or network["branch_sections"] < min_branches):
        return "network_below_minimum"
    return None


def replay_key(diagnosis):
    if diagnosis["decision"] == "no_fall" or diagnosis["technical_failure"]:
        return None
    if diagnosis["candidate_edge"]:
        return "edge:" + diagnosis["candidate_edge"]
    if diagnosis["last_exact_lane"]:
        return "area:" + diagnosis["last_exact_lane"]
    return None


def outcomes(iterations, minimum_success_seeds):
    successful = [item for item in iterations if item["acceptance"]["success"]]
    seeds = Counter(item["seed"] for item in successful)
    # Compare only repeats under the same graph with matching streamed XY trajectories.
    repeat = any(
        item["pose_signature"] is not None and
        any(prior["seed"] == item["seed"] and prior["spawn"] == item["spawn"]
            and prior["network_before"]["excluded"] == item["network_before"]["excluded"]
            and prior["pose_signature"] == item["pose_signature"] for prior in successful[:index])
        for index, item in enumerate(successful))
    return {"successes": len(successful), "successful_seeds": sorted(seeds),
            "reproducible_success": repeat, "qualified": len(seeds) >= minimum_success_seeds and repeat}


def trajectory_signature(rows):
    digest = hashlib.sha256()
    for row in rows:
        position = row["position"]
        if position is None or not all(math.isfinite(x) for x in position):
            return None
        digest.update(struct.pack("!dddd", row["elapsed_s"], *position))
    return digest.hexdigest() if rows else None


def complete_recording(rows, duration, step):
    expected = math.ceil(duration / step)
    return len(rows) == expected and all(
        row["frame"] == rows[0]["frame"] + index
        and math.isclose(row["elapsed_s"], index * step, abs_tol=0.0001)
        and row["position"] is not None
        and all(math.isfinite(value) for value in row["position"])
        for index, row in enumerate(rows)
    )
