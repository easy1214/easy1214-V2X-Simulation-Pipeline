"""Audit cubic connector curvature and build an isolated, bounded June U-turn variant."""

import argparse
from dataclasses import dataclass
import itertools
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from map_manifest import file_identity


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float

    def offset(self, lateral, longitudinal=0):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return (self.x + longitudinal*c - lateral*s, self.y + longitudinal*s + lateral*c)


@dataclass(frozen=True)
class Arc:
    start: Pose
    curvature: float
    length: float

    def point(self, distance):
        yaw = self.start.yaw + self.curvature * distance
        return Pose(self.start.x + (math.sin(yaw)-math.sin(self.start.yaw))/self.curvature,
                    self.start.y - (math.cos(yaw)-math.cos(self.start.yaw))/self.curvature, yaw)

    def left_offset(self, width):
        x, y = self.start.offset(width)
        factor = 1 - width*self.curvature
        if factor <= 0:
            raise ValueError("Reference-line offset would fold")
        return Arc(Pose(x, y, self.start.yaw), self.curvature/factor, self.length*factor)


def three_arc_paths(start, end, radii):
    """Enumerate tangent LRL/RLR U-turn candidates at the given lane-center radii."""
    first, middle, last = radii
    reach_a, reach_b = first+middle, last+middle
    for sign in (-1, 1):
        a, b = start.offset(sign*first), end.offset(sign*last)
        dx, dy = b[0]-a[0], b[1]-a[1]
        separation = math.hypot(dx, dy)
        if not abs(reach_a-reach_b) < separation <= reach_a+reach_b:
            continue
        along = (separation**2+reach_a**2-reach_b**2)/(2*separation)
        height = math.sqrt(max(0,reach_a**2-along**2))
        for side in (-1, 1):
            c = (a[0]+(along*dx-side*dy*height)/separation,
                 a[1]+(along*dy+side*dx*height)/separation)
            join_a = tuple(x+(y-x)*first/reach_a for x,y in zip(a,c,strict=True))
            join_b = tuple(x+(y-x)*last/reach_b for x,y in zip(b,c,strict=True))
            point = start
            arcs = []
            for center, target, turn, radius in (
                (a, join_a, sign, first), (c, join_b, -sign, middle),
                (b, (end.x, end.y), sign, last),
            ):
                p = math.atan2(point.y-center[1], point.x-center[0])
                q = math.atan2(target[1]-center[1], target[0]-center[0])
                length = (turn*(q-p)) % math.tau * radius
                arc = Arc(point, turn/radius, length)
                arcs.append(arc)
                point = arc.point(length)
            yield arcs


def inside_polygon(p, polygon):
    """Even/odd point-in-polygon test, with edges accepted."""
    x,y = p
    inside = False
    for (ax,ay),(bx,by) in zip(polygon, polygon[1:]+polygon[:1]):
        cross = (x-ax)*(by-ay)-(y-ay)*(bx-ax)
        if abs(cross) < 1e-8 and min(ax,bx)-1e-8 <= x <= max(ax,bx)+1e-8 and min(ay,by)-1e-8 <= y <= max(ay,by)+1e-8:
            return True
        if (ay > y) != (by > y) and x < ax+(y-ay)*(bx-ax)/(by-ay):
            inside = not inside
    return inside


def samples(arcs, step=0.05):
    for arc in arcs:
        count = max(1, math.ceil(arc.length/step))
        for index in range(count+1):
            yield arc.point(arc.length*index/count)


def approach_pose(road, at_end):
    geometries = road.findall("planView/geometry")
    geom = geometries[-1] if at_end else geometries[0]
    width = road.find(".//lane[@id='-1']/width")
    if geom.find("line") is None or width is None or any(float(width.get(k)) for k in "bcd"):
        raise ValueError("This experiment expects straight approaches and constant width")
    if road.find("lanes/laneOffset") is not None:
        raise ValueError("Approach must have zero lane offset")
    pose = Pose(*(float(geom.get(key)) for key in ("x","y","hdg")))
    x,y = pose.offset(-float(width.get("a"))/2, float(geom.get("length")) if at_end else 0)
    return Pose(x,y,pose.yaw)


def cubic_curvature(coeff, fraction):
    a,b,c,d,e,f = coeff
    x,y = a+2*b*fraction+3*c*fraction**2, d+2*e*fraction+3*f*fraction**2
    dx,dy = 2*b+6*c*fraction, 2*e+6*f*fraction
    speed = math.hypot(x,y)
    return None if speed < 1e-10 else (x*dy-y*dx)/speed**3


def audit_cubics(root, samples_per_curve=401):
    """Screen constant-width first sections and constant offsets, reporting skipped curves."""
    scanned = skipped = 0
    findings = []
    for road in root.findall("road"):
        if road.get("junction") == "-1":
            continue
        section = road.findall("lanes/laneSection")
        offsets = road.findall("lanes/laneOffset")
        cubics = road.findall("planView/geometry/paramPoly3")
        if not cubics:
            continue
        if len(section)!=1 or len(offsets)>1 or any(float(o.get(k)) for o in offsets for k in "bcd"):
            skipped += len(cubics)
            continue
        base = float(offsets[0].get("a")) if offsets else 0
        for direction, factor in (("right",-1),("left",1)):
            lateral = base
            lanes = sorted(section[0].findall(f"{direction}/lane"), key=lambda lane: abs(int(lane.get("id"))))
            for lane in lanes:
                widths = lane.findall("width")
                if len(widths)!=1 or any(float(widths[0].get(k)) for k in "bcd"):
                    skipped += len(cubics)
                    break
                width = float(widths[0].get("a"))
                center = lateral+factor*width/2
                lateral += factor*width
                if lane.get("type")!="driving":
                    continue
                for cubic in cubics:
                    if cubic.get("pRange") != "normalized":
                        skipped += 1
                        continue
                    scanned += 1
                    coeff = [float(cubic.get(k)) for k in ("bU","cU","dU","bV","cV","dV")]
                    curvature = [cubic_curvature(coeff,i/(samples_per_curve-1)) for i in range(samples_per_curve)]
                    valid = [k for k in curvature if k is not None]
                    factors = [1-center*k for k in valid]
                    if not factors or min(factors) <= 0.1 or len(valid)!=len(curvature):
                        findings.append({"road":road.get("id"),"lane":lane.get("id"),
                                         "min_offset_scale":min(factors) if factors else None,
                                         "stationary_reference_sample":len(valid)!=len(curvature)})
    return {"sampled_lane_curves":scanned,"skipped_lane_curves":skipped,"findings":findings}


def update_connector(road, arcs, lane_width):
    """Replace only plan geometry and station length of the single-lane connector."""
    references = [arc.left_offset(lane_width/2) for arc in arcs]
    plan = road.find("planView")
    lanes = road.find("lanes")
    plan.clear()
    station = 0.0
    for reference in references:
        values = {"s": station, "x": reference.start.x, "y": reference.start.y,
                  "hdg": reference.start.yaw, "length": reference.length}
        element = ET.SubElement(plan, "geometry",
                                {key: f"{value:.10f}" for key, value in values.items()})
        ET.SubElement(element, "arc", {"curvature": f"{reference.curvature:.12f}"})
        station += reference.length
    road.set("length", f"{station:.10f}")
    lanes.remove(lanes.find("laneOffset"))
    return station


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("sumo_net", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--wheelbase",type=float,required=True)
    parser.add_argument("--track",type=float,required=True)
    parser.add_argument("--outer-angle",type=float,required=True)
    parser.add_argument("--half-length",type=float,required=True)
    parser.add_argument("--half-width",type=float,required=True)
    args = parser.parse_args()
    dimensions = (args.wheelbase,args.track,args.half_length,args.half_width)
    if not all(math.isfinite(x) and x > 0 for x in dimensions) or not 0 < args.outer_angle < 90:
        parser.error("vehicle dimensions and steering angle must be physically meaningful")
    args.output_dir.mkdir(parents=True,exist_ok=False)
    root = ET.parse(args.source).getroot()
    before = audit_cubics(root)
    original,turn,leaving = (root.find(f"road[@id='{number}']") for number in (1001,1390,1117))
    start,end = approach_pose(original,True),approach_pose(leaving,False)
    sumo = ET.parse(args.sumo_net)
    node = sumo.find("junction[@id='4441728649']")
    polygon = [tuple(map(float,p.split(","))) for p in node.get("shape").split()]
    # SUMO net coordinates use a separate translation. Align the incoming lane end.
    lane = sumo.find("edge[@id='-446966064']/lane[@index='2']")
    x,y = map(float,lane.get("shape").split()[-1].split(","))
    polygon = [(px+start.x-x,py+start.y-y) for px,py in polygon]
    # The outer front-wheel angle limits rear axle radius. Convert to the actor-center
    # radius using the measured near-symmetric axle layout.
    rear_radius = args.wheelbase / math.tan(math.radians(args.outer_angle)) - args.track/2
    actor_radius = math.hypot(rear_radius,args.wheelbase/2)
    width = 3.2
    candidates = []
    def covered(p):
        if inside_polygon(p,polygon):
            return True
        for pose,direction in ((start,-1),(end,1)):
            dx,dy=p[0]-pose.x,p[1]-pose.y
            along=direction*(math.cos(pose.yaw)*dx+math.sin(pose.yaw)*dy)
            right=-math.sin(pose.yaw)*dx+math.cos(pose.yaw)*dy
            if -0.07 <= along <= args.half_length+0.07 and abs(right) <= width/2+0.07:
                return True
        return False

    lower_bound = max(actor_radius, width/2+0.01)
    radii = [lower_bound+d for d in (0,0.10,0.25,0.50,0.75)]
    for radii_sequence in itertools.product(radii,repeat=3):
        for arcs in three_arc_paths(start,end,radii_sequence):
            poses=list(samples(arcs))
            strip_misses=sum(not covered(p.offset(d)) for p in poses for d in (-width/2,width/2))
            body_misses=sum(not covered(p.offset(d,a)) for p in poses
                            for d in (-args.half_width,args.half_width)
                            for a in (-args.half_length,args.half_length))
            candidates.append((strip_misses,body_misses,sum(a.length for a in arcs),radii_sequence,arcs))
    if not candidates:
        parser.error("no candidate fits the endpoint constraints")
    candidates.sort(key=lambda c:(c[0]+c[1],c[2]))
    strip,body,length,radii_sequence,arcs=candidates[0]
    details = {"source":file_identity(args.source.resolve()),"junction":19,"road":1390,"sumo_net":file_identity(args.sumo_net.resolve()),
               "vehicle":{key:getattr(args,key) for key in ("wheelbase","track","outer_angle","half_length","half_width")},
               "minimum_rear_axle_radius_m":rear_radius,"minimum_actor_center_radius_m":actor_radius,
               "candidate_radii_m":radii_sequence,"candidate_length_m":length,
               "misses":{"lane_edge_samples":strip,"body_corner_samples":body},
               "candidate_screen":[list(c[:4]) for c in candidates],"audit_before":before,
               "junction_polygon_xodr":polygon,
               "candidate_center_xodr":[[p.x,p.y,p.yaw] for p in samples(arcs)],
               "status":"rejected_footprint" if strip or body else "accepted_screen"}
    if not strip and not body:
        reference_length = update_connector(turn, arcs, width)
        output=args.output_dir/"june_experimental.xodr"
        ET.indent(root,space="    ")
        ET.ElementTree(root).write(output,encoding="utf-8",xml_declaration=True)
        details.update(output=file_identity(output.resolve()), reference_length_m=reference_length,
                       modifications=["road 1390 planView", "road 1390 length", "road 1390 laneOffset removed"])
    (args.output_dir/"experiment.json").write_text(json.dumps(details,indent=2)+"\n")
    print(details["status"],"radii",radii_sequence,"strip misses",strip,"body misses",body)


if __name__=="__main__":
    main()
