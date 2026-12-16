#!/usr/bin/env python3

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET


SHOULDER_WIDTH_METERS = 2.0


def make_shoulder_lane(lane_id: int) -> ET.Element:
    lane = ET.Element(
        "lane",
        {
            "id": str(lane_id),
            "type": "shoulder",
            "level": "true",
        },
    )

    ET.SubElement(lane, "link")

    ET.SubElement(
        lane,
        "width",
        {
            "sOffset": "0",
            "a": f"{SHOULDER_WIDTH_METERS:.2f}",
            "b": "0",
            "c": "0",
            "d": "0",
        },
    )

    ET.SubElement(
        lane,
        "roadMark",
        {
            "sOffset": "0",
            "type": "none",
            "weight": "standard",
            "color": "standard",
            "width": "0.0",
        },
    )

    return lane


def contains_driving_lane(side: ET.Element | None) -> bool:
    if side is None:
        return False

    return any(
        lane.get("type") == "driving"
        for lane in side.findall("lane")
    )


def contains_outer_safety_lane(side: ET.Element | None) -> bool:
    if side is None:
        return False

    safety_types = {"shoulder", "sidewalk", "border"}

    return any(
        lane.get("type") in safety_types
        for lane in side.findall("lane")
    )


def add_right_shoulder(lane_section: ET.Element) -> bool:
    right = lane_section.find("right")

    if right is None or not contains_driving_lane(right):
        return False

    if contains_outer_safety_lane(right):
        return False

    lane_ids = [
        int(lane.get("id", "0"))
        for lane in right.findall("lane")
    ]

    if not lane_ids:
        return False

    new_lane_id = min(lane_ids) - 1
    right.append(make_shoulder_lane(new_lane_id))

    return True


def add_left_shoulder(lane_section: ET.Element) -> bool:
    left = lane_section.find("left")

    if left is None or not contains_driving_lane(left):
        return False

    if contains_outer_safety_lane(left):
        return False

    lane_ids = [
        int(lane.get("id", "0"))
        for lane in left.findall("lane")
    ]

    if not lane_ids:
        return False

    new_lane_id = max(lane_ids) + 1

    # Positive lane IDs are conventionally stored from outside to inside.
    left.insert(0, make_shoulder_lane(new_lane_id))

    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Add shoulder lanes to an OpenDRIVE file.")
    parser.add_argument("input_xodr", type=Path)
    parser.add_argument("output_xodr", type=Path)
    args = parser.parse_args()
    input_path = args.input_xodr.resolve()
    output_path = args.output_xodr.resolve()
    same_file = input_path.exists() and output_path.exists() and input_path.samefile(output_path)
    if input_path == output_path or same_file:
        parser.error("input and output OpenDRIVE files must be different")
    try:
        tree = ET.parse(input_path)
    except (OSError, ET.ParseError) as error:
        parser.exit(1, f"Cannot read OpenDRIVE input {input_path}: {error}\n")
    root = tree.getroot()
    if root.tag != "OpenDRIVE" or not root.findall("road"):
        parser.exit(1, f"Invalid OpenDRIVE input {input_path}: expected OpenDRIVE roads\n")

    right_shoulders = 0
    left_shoulders = 0

    for lane_section in root.findall(".//laneSection"):
        if add_right_shoulder(lane_section):
            right_shoulders += 1

        if add_left_shoulder(lane_section):
            left_shoulders += 1

    try:
        ET.indent(tree, space="    ")
    except AttributeError:
        pass

    try:
        tree.write(output_path, encoding="UTF-8", xml_declaration=True)
    except OSError as error:
        parser.exit(1, f"Cannot write OpenDRIVE output {output_path}: {error}\n")

    print(f"Input:  {input_path}")
    print(f"Output: {output_path}")
    print(f"Added right shoulders: {right_shoulders}")
    print(f"Added left shoulders:  {left_shoulders}")
    print(
        f"Total added shoulders: "
        f"{right_shoulders + left_shoulders}"
    )


if __name__ == "__main__":
    main()
