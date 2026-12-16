"""Load an explicitly selected OpenDRIVE file into CARLA."""

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from map_manifest import CARLA_PARAMETERS, write_manifest


def load_map(path: Path, manifest_path: Path | None) -> None:
    manifest = None
    load = {"status": "not_attempted", "parameters": CARLA_PARAMETERS}
    if manifest_path is not None:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        load = manifest["carla_load"]
        if load["status"] != "not_attempted":
            raise ValueError(f"{manifest_path}: CARLA load already recorded")
        load["parameters"] = CARLA_PARAMETERS

    try:
        data = path.read_bytes()
        xodr = data.decode("utf-8")
        root = ET.fromstring(xodr)
        if root.tag != "OpenDRIVE" or not root.findall("road"):
            raise ValueError("expected an OpenDRIVE document with roads")
        digest = hashlib.sha256(data).hexdigest()

        if manifest_path is not None:
            selection = load["selected"]
            expected = (manifest_path.parent / selection["path"]).resolve()
            if path != expected or digest != selection["sha256"]:
                raise ValueError("file or SHA-256 does not match the manifest selection")

        import carla

        client = carla.Client("localhost", 2000)
        client.set_timeout(60.0)
        params = carla.OpendriveGenerationParameters(**CARLA_PARAMETERS)
        load.update(
            status="request_started",
            submitted={"path": str(path), "sha256": digest},
        )
        if manifest_path is not None:
            write_manifest(manifest_path, manifest)
        print(f"Sending OpenDRIVE to CARLA: {path} (SHA-256: {digest})", flush=True)
        world = client.generate_opendrive_world(xodr, params)
        carla_map = world.get_map()
        map_name = carla_map.name
        load.update(status="confirmed", world_map=map_name)
        print(f"Loaded map: {map_name}")
    except (OSError, ValueError, ET.ParseError, ImportError, RuntimeError) as error:
        load.update(status="failed", error=str(error))
        raise
    finally:
        if manifest_path is not None:
            write_manifest(manifest_path, manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_xodr", type=Path)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    try:
        manifest_path = args.manifest.resolve() if args.manifest is not None else None
        load_map(args.input_xodr.resolve(), manifest_path)
    except (OSError, ValueError, ET.ParseError, ImportError, RuntimeError, KeyError) as error:
        parser.exit(1, f"Cannot load OpenDRIVE file {args.input_xodr}: {error}\n")


if __name__ == "__main__":
    main()
