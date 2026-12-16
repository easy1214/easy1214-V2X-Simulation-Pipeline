"""Read the validated Mitsuba export geometry without a Sionna solver."""

import xml.etree.ElementTree as ET

import mitsuba as mi
import numpy as np


def load_meshes(scene):
    meshes = {}
    scene_root = ET.parse(scene).getroot()
    for shape in scene_root.findall("shape"):
        if shape.get("type") != "ply" or shape.find("transform") is not None:
            raise ValueError("Unexpected shape types or unapplied XML transformations")
        path = scene.parent / shape.find("string[@name='filename']").get("value")
        meshes[path.stem] = mi.load_dict({"type": "ply", "filename": str(path)})
    return meshes


def map_triangles(scene, export):
    """Project exported road and building roof triangles to local east/north."""
    for name, mesh in load_meshes(scene).items():
        if "_roads_" in name:
            layer = "roads"
        elif "buildings-roof" in name:
            layer = "buildings"
        else:
            continue
        params = mi.traverse(mesh)
        xy = export.inverse(np.asarray(params["vertex_positions"]).reshape(-1, 3))[:, :2]
        faces = np.asarray(params["faces"]).reshape(-1, 3)
        yield layer, xy[faces]
