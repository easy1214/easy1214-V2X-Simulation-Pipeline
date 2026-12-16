"""Assess exact, hash-bound mobility and V2X scenarios using existing evidence only."""

import argparse
from collections import Counter
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from analyze_transfer_map import osm_inventory
from experimental_iterative_validation import trajectory_signature
from experimental_map_validation import profile_key
from map_manifest import file_identity, read_xml, scene_identity, write_manifest
from pipeline_contract import mobility_signature, scenario_config, validate_config
from suitability_evidence import (document, fleet_record, good_checks, inspect_channels, relative_trajectory,
                                  same, single_record, verify_files)

STATES = {
    "not_investigated":"Nicht untersucht", "statically_suitable":"Statisch geeignet",
    "experimentally_limited":"Experimentell eingeschränkt geeignet",
    "mobility_validated":"Für diese Mobilitätskonfiguration validiert",
    "v2x_validated":"Für diese V2X-Konfiguration validiert",
    "criteria_not_met":"Validierungskriterien nicht erfüllt",
    "technical_error":"Technischer Fehler",
    "missing_or_incompatible_evidence":"Fehlende oder inkompatible Evidenz",
}
LIMITATIONS = [
    "Nachweis auf den tatsächlich geprüften Seeds, Startlagen, Fahrzeugen und Einstellungen.",
    "Statische Hinweise oder punktuelle Mesh-Treffer liefern keine Fahrfreigabe.",
    "Mehrdeutige Problemstellen und technische Hänger erzeugen keine Ausschlüsse.",
    "V2X-Nachweise basieren auf statischer Szene und virtuellen Antennen. Sie gelten für die referenzierten Links und Abtastungen.",
    "Für jede neue CARLA-Ausführung gilt eine eigene vollständige Rohdaten- und Antennenprüfung.",
]


def evidence_error(error, scope):
    return dict(scope=scope,kind="missing" if isinstance(error,FileNotFoundError) else "incompatible",
                detail=str(error))


def static_assessment(files, refs, identity, kind):
    manifest=document(files["manifest"])
    o=read_xml(files["osm"],"osm")
    integrity=osm_inventory(o)
    x=read_xml(files["xodr"],"OpenDRIVE")
    measured={"osm":refs["osm"]["sha256"],"xodr":refs["xodr"]["sha256"],
              "scene":scene_identity(files["scene"],files["scene"].parent.parent)["sha256"]}
    same(identity,measured,"Map bytes or referenced scene meshes differ")
    same(manifest["osm"]["archive"]["sha256"],identity["osm"],"Manifest OSM differs")
    if manifest["shoulders"]["enabled"] and kind!="modern":
        raise ValueError("This evidence adapter expects the original unshouldered OpenDRIVE")
    load=manifest["carla_load"]
    graph=document(files["graph"])
    runtime=document(files["carla"])
    if kind=="modern":
        selected = manifest["shoulders"]["artifact"] if manifest["shoulders"]["enabled"] else manifest["opendrive"]
        same(selected["sha256"],identity["xodr"],"Manifest XODR differs")
        same(load["selected"]["sha256"],identity["xodr"],"Selected CARLA input differs")
        if load["status"]=="confirmed" or "submitted" in load:
            same(load.get("submitted",{}).get("sha256"),identity["xodr"],"Submitted CARLA input differs")
        same(graph["identity"],{k+"_sha256":v for k,v in identity.items()},"Analysis belongs to another map")
        graph=graph["inventory"]
        # Compare the live RPC inventory with its raw offline counterpart.
        # The navigation graph has already removed self-links and out-of-scope pairs.
        raw_edges=graph.get("raw_driving_topology",len(graph["edges"]))
        readiness=(load["status"]=="confirmed" and runtime["live_edges"]==raw_edges
                   and runtime.get("offline_edges",raw_edges)==raw_edges
                   and not runtime.get("live_only") and not runtime.get("offline_only"))
        driving=runtime["live"]["waypoints_5m"]
        starts=graph["assessment"]["candidates"]
        eligible=[v for v in starts.values() if v["eligible"]]
        reach=max((v["reachable_sections"] for v in eligible),default=0)
        scene_generated=manifest["sionna_scene"]["status"]=="generated"
        same(manifest["sionna_scene"]["sha256"],identity["scene"],"Manifest scene differs")
        risks=sum(bool(e["geometric_features"]) for e in graph["edges"].values())
        scene_result=document(files["scene_load"])
        scene_loaded=scene_result["status"]=="loaded"
    elif kind=="legacy_wp4":
        same(refs["conversion_xodr"]["sha256"],manifest["opendrive"]["sha256"],"WP4 conversion hash differs")
        same(refs["conversion_osm"]["sha256"],identity["osm"],"WP4 archive differs")
        baseline=read_xml(files["conversion_xodr"],"OpenDRIVE")
        for item in (baseline,x):
            item.find("header").attrib.pop("date",None)
        same(ET.tostring(baseline),ET.tostring(x),"WP4 conversion differs beyond its timestamp")
        same(graph["source"]["sha256"],identity["xodr"],"Legacy graph belongs to another XODR")
        mobility=document(files["live_report"])["report"]
        same(mobility["xodr_sha256"],identity["xodr"],"Live CARLA report belongs to another map")
        readiness=mobility["status"]=="completed" and bool(runtime["first_waypoints"])
        driving=len(document(files["offline_waypoints"]))
        checkpoint=document(files["graph_checkpoint"])
        same(checkpoint["profile"]["xodr_sha256"],identity["xodr"],"Mobility checkpoint belongs to another map")
        same(profile_key(checkpoint["profile"]),checkpoint["profile_sha256"],"Legacy checkpoint profile differs")
        network=checkpoint["initial_iteration_network"]
        eligible=network["eligible_starts"]
        reach=max(network["reach_from_start"].values(),default=0)
        scene_result=document(files["scene_load"])
        same(scene_result["identities"],identity,"Legacy scene load used a different identity")
        scene_generated=scene_loaded=(scene_result["stage"]=="completed" and files["scene"].is_file())
        risks=sum(bool(e["geometric_flags"]) for e in graph["edges"].values())
    else:
        raise ValueError("Unsupported static evidence format")
    driving_lanes=sum(l.get("type")=="driving" for l in x.findall("road/lanes/laneSection/*/lane"))
    checks=dict(osm_integrity=bool(integrity["counts"]["way"]),
                opendrive_generation=bool(driving_lanes),carla_initialization=readiness,
                sionna_scene_generation=scene_generated,sionna_scene_loaded=scene_loaded,
                driving_waypoints=driving>0,eligible_starts=bool(eligible),
                directed_reachability=bool(graph["edges"]) and reach>1)
    if kind=="modern" and "ray_counts" in runtime:
        counts=runtime["ray_counts"]
        checks["static_road_mesh"]=counts.get("hit",0)>0 and not counts.get("error",0)
    technical=load["status"]=="failed" or manifest["map_generation"]["status"]=="failed"
    state="technical_error" if technical else "statically_suitable" if good_checks(checks) else "criteria_not_met"
    return dict(status=state,
                checks=checks,inventory=dict(roads=len(x.findall("road")),lanes=len(graph["lanes"]),
                directed_edges=len(graph["edges"]),geometric_risk_edges=risks,driving_waypoint_samples=driving,
                eligible_starts=len(eligible),maximum_reachable_sections=reach,
                missing_osm_relation_members=integrity["missing_relation_members"]),
                versions={"carla":runtime["version"],"sionna_rt":scene_result.get(
                          "version",scene_result.get("software",{}).get("sionna-rt"))},
                generation_parameters=load["parameters"],
                source_kind=kind,artifacts=refs,
                technical_errors=[load.get("error") or manifest["map_generation"].get("error") or
                                  "Recorded initialization or conversion failure"] if technical else [])


def coordinate_assessment(files, refs, identity):
    t=document(files["transform"])
    same(t["identities"],identity,"Coordinate transform belongs to another map or scene")
    wp4_scene=t.get("scene_identity")
    if wp4_scene is not None:
        same(scene_identity(files["scene"],files["scene"].parent.parent),wp4_scene,
             "Coordinate scene mesh inventory differs")
    passed="alignment" in files and good_checks(document(files["alignment"])["checks"])
    if passed:
        measured=document(files["antenna_measurement"])
        expected=list(measured["center"])
        expected[2]+=measured["extent"][2]+.1
        same(t["virtual_antenna_local_m"],expected,"Virtual antenna geometry differs from WP4 measurement")
    selected={k:refs[k] for k in ("osm","xodr","scene","transform","alignment","antenna_measurement") if k in refs}
    return dict(status="validated" if passed else "candidate_only",artifacts=selected,
                local_antenna=t.get("virtual_antenna_local_m"),antenna=t.get("em_polarization"),
                measured_vehicle="vehicle.tesla.model3" if passed else None)


def add_case(root, case, identity, coords, common):
    refs=case["files"]
    radio_roles={"channel_run","channel_config","geometry","channels","station"}
    files=verify_files(root,{k:v for k,v in refs.items() if k not in radio_roles})
    load={"fleet":fleet_record,"single":single_record}[case["format"]]
    result,frames=load(refs,files,identity,case["id"])
    if "repeat_frames" in files:
        repeated=verify_files(root,{key:refs[key] for key in ("repeat_frames","repeat_report")})
        duplicate={**files,"frames":repeated["repeat_frames"],"report":repeated["repeat_report"]}
        duplicate_refs=dict(refs,frames=refs["repeat_frames"],report=refs["repeat_report"])
        if "repeat_configuration" in files:
            duplicate["configuration"]=files["repeat_configuration"]
        if "repeat_diagnosis" in files:
            duplicate["diagnosis"]=files["repeat_diagnosis"]
        rep,other=load(duplicate_refs,duplicate,identity,case["repeat_id"])
        same(mobility_signature(rep["mobility"]),mobility_signature(result["mobility"]),
             "Repeat differs in mobility settings")
        if case["format"]=="fleet":
            exact=relative_trajectory(frames)==relative_trajectory(other)
        else:
            exact=(trajectory_signature(frames)==trajectory_signature(other)
                   and all(a["orientation_deg"]==b["orientation_deg"] and a["control"]==b["control"]
                           for a,b in zip(frames,other,strict=True)))
        result["reproducibility"]="frame_exact" if exact else "repeat_differs"
    if "channel_run" in refs:
        try:
            radio_files=verify_files(root,{k:v for k,v in refs.items() if k in radio_roles})
            if result["outcome"]!="mobility_validated" or coords["status"]!="validated":
                raise ValueError("Historical radio results lack qualified mobility or coordinates")
            if any(c["model"]!=coords["measured_vehicle"] for c in result["mobility"]["vehicles"]):
                raise ValueError("Vehicle antenna measurement does not apply")
            coord_refs=dict(transform=common["transform"],wp4_validation=common["alignment"],
                            antenna_measurement=common["antenna_measurement"],antenna=coords["antenna"],
                            local_antenna=coords["local_antenna"])
            inspect_channels(radio_files,frames,identity,{**common,**refs},coord_refs,result)
        except (OSError,ValueError,TypeError,KeyError) as error:
            result["radio_issue"]=evidence_error(error,f"{case['id']}.radio")
    return result


def build_inventory(root, catalog):
    if catalog["schema_version"]!=1:
        raise ValueError("Unsupported evidence inventory schema")
    refs=catalog["files"]
    identity=catalog["identity"]
    result=dict(map_name=catalog["map_name"],identity=identity,cases=[],issues=[],observations={})
    try:
        # Keep optional coordinate/campaign files independent of the static stage.
        files=verify_files(root,{k:refs[k] for k in catalog["static_files"]})
        result["static"]=static_assessment(files,refs,identity,catalog["static_kind"])
    except (OSError,ValueError,TypeError,KeyError) as error:
        result["issues"].append(evidence_error(error,"static"))
        result["static"]=dict(status="missing_or_incompatible_evidence",checks={},artifacts=refs)
        result["coordinates"]=dict(status="not_investigated")
        return result
    coords=dict(status="not_investigated")
    if catalog["coordinate_files"]:
        try:
            files=verify_files(root,{k:refs[k] for k in catalog["coordinate_files"]})
            coords=coordinate_assessment(files,refs,identity)
        except (OSError,ValueError,TypeError,KeyError) as error:
            result["issues"].append(evidence_error(error,"coordinates"))
            coords=dict(status="missing_or_incompatible_evidence")
    result["coordinates"]=coords
    for case in catalog["cases"]:
        try:
            entry=add_case(root,case,identity,coords,refs)
            result["cases"].append(entry)
            if "radio_issue" in entry:
                result["issues"].append(entry["radio_issue"])
        except (OSError,ValueError,TypeError,KeyError) as error:
            result["issues"].append(evidence_error(error,case["id"]))
    for label,ref in catalog.get("observations",{}).items():
        try:
            path=verify_files(root,{label:ref})[label]
            data=document(path)
            if "attempts" in data:
                same(data.get("identity",data.get("profile",{}).get("identity")),
                     {k+"_sha256":v for k,v in identity.items()},"Campaign belongs to another map")
                result["observations"][label]=dict(artifact=ref,
                    outcomes=dict(Counter(a["summary"]["category"] for a in data["attempts"])),
                    technical_errors=[dict(id=a["id"],reason=a["report"].get("termination"),
                                           detail=a["report"].get("error")) for a in data["attempts"]
                                      if a["summary"]["category"]=="technical_error"],
                    falls=[a["id"] for a in data["attempts"] if a["summary"]["fall"]],
                    excluded_edges=data.get("excluded_edges",[]))
            elif "repeated_lane_overlaps" in data:
                same(data["identity"],{k+"_sha256":v for k,v in identity.items()},
                     "Positive corridor evidence belongs to another map")
                result["observations"][label]=dict(artifact=ref,
                    local_edge_states=dict(Counter(e["status"] for e in data["edges"].values())),
                    repeated_lane_intervals=len(data["repeated_lane_overlaps"]),excluded_edges=data["excluded"])
            else:
                same(data["xodr_sha256"],identity["xodr"],"Historical summary belongs to another map")
                result["observations"][label]=dict(artifact=ref,excluded_edges=data["excluded"],
                                                   evidence_condition="frozen June mobility selection")
        except (OSError,ValueError,TypeError,KeyError) as error:
            result["issues"].append(evidence_error(error,label))
    return result


def assess(config, evidence):
    validate_config(config)
    result=dict(requested_vehicle_count=config["vehicle_count"],requested_mode=config["mode"],
                static=evidence["static"]["status"],mobility="not_investigated",v2x="not_investigated",
                checks={},missing=[],incompatible=[],not_met=[],technical_errors=[],case=None,
                scientific_limitations=LIMITATIONS,
                next_steps=[],admission=dict(static_validation=False,live_reference_candidate=False,
                                              recorded_channel_experiment=False,qualified_v2x_result=False))
    if config["map"]["identity"] is None:
        result["static"]="not_investigated"
        result["missing"].append("archive_and_derived_map_identity")
        result["next_steps"].append("OSM archivieren und die erzeugten Kartendateien per Hash binden.")
        return result
    if config["map"]["identity"]!=evidence["identity"]:
        result["incompatible"].append("map_identity")
        result["static"]=result["mobility"]=result["v2x"]="missing_or_incompatible_evidence"
        return result
    result["admission"]["static_validation"]=result["static"]=="statically_suitable"
    if not result["admission"]["static_validation"]:
        if result["static"]=="technical_error":
            result["technical_errors"].extend(evidence["static"]["technical_errors"])
        elif result["static"]=="criteria_not_met":
            result["not_met"].append("static_gate")
        else:
            result["missing"].append("static_gate")
        result["next_steps"].append("Kartenartefakte und Initialisierung prüfen.")
        return result
    mobility=config.get("mobility")
    if mobility is None:
        result["missing"].append("exact_mobility_configuration")
        result["next_steps"].append("Eine geprüfte Konfiguration auswählen oder eine eigene begrenzte Validierung erfassen.")
        return result
    selected=next((x for x in evidence["cases"] if x["mobility"]["configuration_id"]==mobility["configuration_id"]),None)
    if selected is None or selected["vehicle_count"]!=config["vehicle_count"]:
        result["mobility"]="missing_or_incompatible_evidence"
        result["missing"].append("recorded_configuration_for_vehicle_count")
        result["next_steps"].append("Evidenz für genau diese Fahrzeuganzahl und Konfiguration bereitstellen.")
        return result
    if (mobility_signature(selected["mobility"])!=mobility_signature(mobility)
            or (config["mode"]=="replay" and mobility["recording_sha256"]!=selected["mobility"]["recording_sha256"])):
        result["mobility"]="missing_or_incompatible_evidence"
        result["incompatible"].append("mobility_profile_seed_start_or_recording")
        return result
    result["case"]=mobility["configuration_id"]
    result["mobility"]=selected["outcome"]
    result["checks"].update(full_pose_record=selected["full_pose_record"],navigation_pass=selected["navigation_pass"],
                            reproducibility=selected["reproducibility"],coordinates=evidence["coordinates"]["status"])
    if not selected["full_pose_record"] and selected["outcome"]=="mobility_validated":
        result["mobility"]="criteria_not_met"
        result["not_met"].append("complete_valid_poses")
        if config["radio"] is not None:
            result["v2x"]="criteria_not_met"
        return result
    if selected["outcome"]!="mobility_validated":
        if selected["outcome"]=="technical_error":
            result["technical_errors"].append(selected.get("technical_cause") or "recorded_mobility_execution_failure")
        else:
            result["not_met"].append("strict_mobility")
        result["next_steps"].append("Die eingeschränkten oder fehlgeschlagenen Fahrdaten separat auswerten.")
        if config["radio"] is not None:
            result["v2x"]="technical_error" if selected["outcome"]=="technical_error" else "criteria_not_met"
        return result
    result["admission"]["live_reference_candidate"]=config["mode"]=="simulate"
    requested=config["radio"]
    if requested is None:
        return result
    if evidence["coordinates"]["status"]!="validated":
        result["missing"].append("accepted_coordinates_and_antenna")
    if selected["radio"] is None or selected.get("geometry_accepted") is not True:
        result["missing"].append("recording_specific_geometry_and_channel_baseline")
    if result["missing"]:
        result["v2x"]="missing_or_incompatible_evidence"
        return result
    reference=selected["radio"]
    result["checks"].update(recording_specific_geometry=True,
                            station_bound=reference["rsu"] is not None if requested["kind"]=="v2i" else True,
                            exact_radio_profile=requested==reference)
    geometry_keys=("kind","vehicle_antennas_m","rsu","antenna")
    comparable_geometry=all(requested[k]==reference[k] for k in geometry_keys)
    comparable_links=set(map(tuple,requested["links"]))<=set(map(tuple,reference["links"]))
    result["admission"]["recorded_channel_experiment"]=(config["mode"]=="replay"
                                                      and comparable_geometry and comparable_links)
    if requested!=reference:
        result["v2x"]="missing_or_incompatible_evidence"
        target="new_radio_validation" if comparable_geometry and comparable_links else "station_links_or_antenna_geometry"
        result["missing"].append(target)
        result["next_steps"].append("Kanalvariante vom historischen Nachweis trennen und die betroffenen Prüfungen wiederholen.")
    elif config["mode"]=="replay":
        result["v2x"]="v2x_validated"
        result["admission"]["qualified_v2x_result"]=True
    else:
        result["v2x"]="not_investigated"
        result["next_steps"].append("Neue Simulationsergebnisse vor Kanalberechnung an eigenen Posen und Links prüfen.")
    return result


def make_requests(catalog, inventory):
    base=dict(osm_input=catalog["files"]["osm"]["path"],identity=inventory["identity"])
    requests=[scenario_config(mode="replay" if c["radio"] else "simulate",**base,
                              vehicle_count=c["vehicle_count"],mobility=c["mobility"],radio=c["radio"])
              for c in inventory["cases"]]
    requests.extend(scenario_config(mode="validate",**base,vehicle_count=n)
                    for n in (1,2,4,8) if not any(c["vehicle_count"]==n for c in inventory["cases"]))
    return requests


def human_report(value):
    inv=value["evidence"]
    lines=[f"# Karteneignung – {inv['map_name']}","",
           f"**Statische Prüfung.** {STATES[inv['static']['status']]}.",""]
    if "inventory" in inv["static"]:
        data=inv["static"]["inventory"]
        lines.extend([f"{data['driving_waypoint_samples']} Driving-Waypoint-Proben, "
                      f"{data['directed_edges']} gerichtete Verbindungen, {data['eligible_starts']} geeignete "
                      f"Startkandidaten und {data['geometric_risk_edges']} statisch markierte Verbindungen.",""])
    lines+=["| Konfiguration | Fahrzeuge | Mobilität | Navigation | V2X | Wiederholung |",
            "|---|---:|---|---|---|---|"]
    recovered={c["mobility"]["configuration_id"]:c for c in inv["cases"]}
    reps={"frame_exact":"Framegenau","repeat_differs":"Abweichende Wiederholung","not_verified_here":"Offen"}
    for row in value["assessments"]:
        r=recovered.get(row["case"],{})
        label=row["case"] or "Ohne konkrete Konfiguration"
        navigation=("Belegt" if r["navigation_pass"] else "Offen") if r else "—"
        lines.append(f"| {label} | {row['requested_vehicle_count']} | {STATES[row['mobility']]} | "
                     f"{navigation} | {STATES[row['v2x']]} | {reps.get(r.get('reproducibility'),'—')} |")
    for c in inv["cases"]:
        if c["outcome"]=="experimentally_limited" and "distance_m" in c["statistics"]:
            distance=f"{c['statistics']['distance_m']:.2f}".replace(".",",")
            lines+=["",f"{c['mobility']['configuration_id']} erfasst {distance} m "
                        f"bei {c['mobility']['seconds']:g} s. Die vorgesehene Zielverbindung wurde nicht beobachtet."]
    lines+=["","## Bindung und offene Voraussetzungen",""]
    for field,digest in inv["identity"].items():
        lines.append(f"- {field.upper()} `{digest}`")
    for issue in inv["issues"]:
        lines.append(f"- {issue['scope']} · {issue['kind']} · {issue['detail']}")
    for label,obs in inv["observations"].items():
        if "outcomes" in obs:
            lines.append(f"- {label} · {len(obs['falls'])} beobachtete Fälle mit Absturz, "
                         f"{len(obs['technical_errors'])} technische Fehler und {len(obs['excluded_edges'])} Ausschlüsse.")
        elif "local_edge_states" in obs:
            states=obs["local_edge_states"]
            lines.append(f"- {states.get('provisional_clean_passage',0)} vorläufig positiv beobachtete und "
                         f"{states.get('repeated_clean_passages',0)} wiederholt lokal befahrene Kanten. "
                         f"Überlappende positive Intervalle auf {obs['repeated_lane_intervals']} Spurabschnitten.")
    for row in value["assessments"]:
        label=row["case"] or f"Anfrage für {row['requested_vehicle_count']} Fahrzeuge"
        open_items=row["missing"]+row["not_met"]+row["incompatible"]+row["technical_errors"]
        if open_items:
            lines.append(f"- {label} · {', '.join(open_items)}")
    lines+=["","## Wissenschaftlicher Geltungsbereich",""]+[f"- {s}" for s in LIMITATIONS]
    return "\n".join(lines)+"\n"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--scenario",type=Path,action="append",default=[])
    args=parser.parse_args()
    catalog=document(args.catalog)
    evidence=build_inventory(args.root.resolve(),catalog)
    requests=[document(p) for p in args.scenario] or make_requests(catalog,evidence)
    value=dict(schema_version=1,catalog=file_identity(args.catalog),evidence=evidence,requests=requests,
               assessments=[assess(c,evidence) for c in requests])
    args.output.mkdir(exist_ok=False,parents=True)
    write_manifest(args.output/"suitability.json",value)
    (args.output/"suitability.md").write_text(human_report(value),encoding="utf-8")
    print(f"{evidence['map_name']}: {evidence['static']['status']}, {len(evidence['cases'])} checked references")
    for issue in evidence["issues"]:
        print(f"{issue['scope']}: {issue['detail']}")


if __name__=="__main__":
    main()
