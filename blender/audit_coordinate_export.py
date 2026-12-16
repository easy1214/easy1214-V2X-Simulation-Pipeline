"""Instrument only the WP4 Blender process; invoke the unchanged exporter."""
import json
from pathlib import Path
import runpy
import sys

import bpy
import blosm
from blosm.parse.osm import Osm
from importlib import import_module

exporter = import_module("mitsuba-blender.io.exporter.export_context")
original_parse = Osm.parse
original_matrix = exporter.ExportContext.transform_matrix
audit = {}

def parse(self, *args, **kwargs):
    result = original_parse(self, *args, **kwargs)
    projection = self.projection
    audit["projection"] = {"type": type(projection).__name__,
                           **{name: getattr(projection, name, None) for name in ("lat", "lon", "k", "radius")}}
    audit["nodes"] = {key: [node.lat, node.lon, *projection.fromGeographic(node.lat, node.lon)]
                      for key, node in self.nodes.items()}
    return result

def matrix(self, value):
    audit["export_axis_matrix"] = [list(row) for row in self.axis_mat]
    return original_matrix(self, value)

Osm.parse = parse
exporter.ExportContext.transform_matrix = matrix
runpy.run_path("blender/import_osm_export_mitsuba.py", run_name="__main__")
audit["blender"] = bpy.app.version_string
audit["blosm"] = blosm.bl_info["version"]
audit["mitsuba_blender"] = import_module("mitsuba-blender").bl_info["version"]
audit["objects"] = [{"name": obj.name, "matrix_world": [list(r) for r in obj.matrix_world]}
                    for obj in bpy.context.scene.objects if obj.type == "MESH"]
output = Path(sys.argv[sys.argv.index("--")+2])
output.with_name("blender_audit.json").write_text(json.dumps(audit))
