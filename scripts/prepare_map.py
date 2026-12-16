"""Prepare and document the maps for one pipeline run."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from map_manifest import CARLA_PARAMETERS, file_identity, read_xml, scene_identity, write_manifest

PROJECT_DIR = Path(__file__).resolve().parents[1]


def update_map(run, stage, run_command, action, *, initialize=None):
    """Persist each map stage, including evidence left by a failed subprocess."""
    path = run / "map_manifest.json"
    if initialize is not None:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(initialize, stream, indent=2)
            stream.write("\n")
        manifest = initialize
    else:
        manifest = json.loads(path.read_text())
    manifest["map_generation"].update(status="in_progress", stage=stage)
    write_manifest(path, manifest)
    try:
        action(manifest, run_command)
    except Exception as error:
        manifest["map_generation"].update(status="failed", error=str(error))
        if stage == "sionna_scene":
            manifest["sionna_scene"].update(status="failed", error=str(error))
        raise
    finally:
        write_manifest(path, manifest)


def checked(command):
    subprocess.run(command, check=True)


def archive_osm(source, run, shoulders, maps_only=False):
    manifest = {
        "schema_version": 1,
        "osm": {"input_argument": str(source), "source_path": str(Path(source).resolve())},
        "map_generation": {},
        "shoulders": {"enabled": shoulders, "status": "pending" if shoulders else "disabled"},
        "sionna_scene": {"status": "skipped" if maps_only else "pending"},
        "carla_load": {"status": "not_attempted", "parameters": CARLA_PARAMETERS},
    }

    def archive(data, _):
        target = run / "map.osm"
        shutil.copyfile(source, target)
        data["osm"]["archive"] = file_identity(target, run)
        read_xml(target, "osm")
        data["map_generation"].update(status="prepared", stage="osm_archived")

    update_map(run, "archive_osm", checked, archive, initialize=manifest)


def convert_map(run, command=checked, *, audit=False):
    def convert(data, run_command):
        run_command(["netconvert", "--osm-files", run / "map.osm", "--opendrive-output", run / "map.xodr"]
                    + (["--output-file", run / "sumo.net.xml"] if audit else []))
        xodr = read_xml(run / "map.xodr", "OpenDRIVE")
        if not xodr.findall("road"):
            raise ValueError("No roads generated from OSM input")
        data["opendrive"] = file_identity(run / "map.xodr", run)
        selected = data["opendrive"]
        generation = data["map_generation"]
        generation.update(roads=len(xodr.findall("road")), junctions=len(xodr.findall("junction")))
        print(f"Roads: {generation['roads']}; junctions: {generation['junctions']}")
        if data["shoulders"]["enabled"]:
            try:
                run_command([sys.executable, PROJECT_DIR / "scripts/add_shoulders.py",
                             run / "map.xodr", run / "map_with_shoulders.xodr"])
            except Exception:
                data["shoulders"]["status"] = "failed"
                raise
            selected = file_identity(run / "map_with_shoulders.xodr", run)
            data["shoulders"].update(status="generated", artifact=selected)
        data["carla_load"]["selected"] = selected
        generation.update(status="prepared", stage="opendrive_ready")

    update_map(run, "netconvert", command, convert)


def generate_scene(run, command=checked, *, audit=False, local_osm_only=False):
    def generate(data, run_command):
        scene = data["sionna_scene"]
        scene["status"] = "in_progress"
        scene_dir = run / "sionna_scene"
        scene_dir.mkdir()
        mitsuba = scene_dir / "mitsuba_scene.xml"
        sionna = scene_dir / "osm_sionna_scene.xml"
        script = "audit_coordinate_export.py" if audit else "import_osm_export_mitsuba.py"
        blender = PROJECT_DIR / "tools/blender_versions/blender-4.2.22-linux-x64/blender"
        export_args = ["--local-osm-only"] if local_osm_only else []
        if local_osm_only:
            scene["relation_member_policy"] = "archived_osm_only"
        run_command([blender, "--background", "--python-exit-code", "1", "--python",
                     PROJECT_DIR / "blender" / script, "--", run / "map.osm", mitsuba, *export_args])
        run_command([PROJECT_DIR / "sionna/.venv/bin/python",
                     PROJECT_DIR / "sionna/fix_mitsuba_materials_for_sionna.py", mitsuba, sionna])
        scene.update(status="generated", **scene_identity(sionna, run))
        data["map_generation"].update(status="completed", stage="scene_ready")

    update_map(run, "sionna_scene", command, generate)


def prepare(input_arg: str, run_dir: Path, shoulders: bool, maps_only: bool) -> None:
    run = run_dir.resolve()
    archive_osm(input_arg, run, shoulders, maps_only)
    convert_map(run)
    if not maps_only:
        generate_scene(run)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_osm")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--without-shoulders", action="store_true")
    parser.add_argument("--maps-only", action="store_true")
    args = parser.parse_args()
    try:
        prepare(args.input_osm, args.run_dir, not args.without_shoulders, args.maps_only)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Map preparation failed: {error}\n")


if __name__ == "__main__":
    main()
