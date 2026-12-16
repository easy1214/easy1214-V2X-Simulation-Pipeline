"""Record the identity of map inputs and generated artifacts."""

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET


CARLA_PARAMETERS = {
    "vertex_distance": 2.0,
    "max_road_length": 50.0,
    "wall_height": 0.0,
    "additional_width": 0.6,
    "smooth_junctions": True,
    "enable_mesh_visibility": True,
}


def file_identity(path: Path, relative_to: Path | None = None) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "path": str(path.relative_to(relative_to) if relative_to else path),
        "sha256": digest.hexdigest(),
    }


def read_xml(path: Path, root_tag: str) -> ET.Element:
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError) as error:
        raise ValueError(f"{path}: {error}") from error
    if root.tag != root_tag:
        raise ValueError(f"{path}: expected <{root_tag}>, found <{root.tag}>")
    return root


def write_manifest(path: Path, manifest: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def scene_identity(path: Path, run_dir: Path) -> dict:
    root = read_xml(path, "scene")
    if root.find(".//include") is not None:
        raise ValueError(f"{path}: scene includes are not supported for artifact hashing")
    references = {
        node.get("value")
        for node in root.findall(".//string[@name='filename']")
    }
    if not references or not all(references):
        raise ValueError(f"{path}: missing scene file references")

    files = []
    for reference in sorted(references):
        asset = (path.parent / reference).resolve()
        if Path(reference).is_absolute() or not asset.is_relative_to(path.parent):
            raise ValueError(f"{path}: scene reference must stay inside the scene directory: {reference}")
        files.append(file_identity(asset, run_dir))

    identity = {"xml": file_identity(path, run_dir), "referenced_files": files}
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    identity["sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return identity
