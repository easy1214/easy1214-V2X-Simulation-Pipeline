import bpy
import sys
from pathlib import Path

argv = sys.argv
argv = argv[argv.index("--") + 1:] if "--" in argv else []

if len(argv) < 2:
    raise RuntimeError(
        "Usage: blender --background --python import_osm_export_mitsuba.py -- <input.osm> <output.xml> [--local-osm-only]"
    )

osm_file = Path(argv[0]).expanduser().resolve()
xml_out = Path(argv[1]).expanduser().resolve()
xml_out.parent.mkdir(parents=True, exist_ok=True)

print("Input OSM:", osm_file)
print("Output Mitsuba XML:", xml_out)

# Clear default Blender scene
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()

# Configure Blosm
addon = bpy.context.scene.blosm
addon.dataType = "osm"
addon.osmSource = "file"
addon.osmFilepath = str(osm_file)
if "--local-osm-only" in argv[2:]:
    addon.loadMissingMembers = False
    print("Blosm relation members are limited to the archived OSM file")

addon.buildings = True
addon.roads = True

if hasattr(addon, "vegetation"):
    addon.vegetation = True
if hasattr(addon, "forests"):
    addon.forests = True
if hasattr(addon, "water"):
    addon.water = True

print("Importing OSM with Blosm...")
result = bpy.ops.blosm.import_data()
print("Blosm import result:", result)

# Convert relevant CURVE objects to MESH.
# Blosm also creates profile_* helper curves; these are skipped.
print("Converting curves to meshes...")
for obj in list(bpy.context.scene.objects):
    if obj.type == "CURVE" and not obj.name.startswith("profile_"):
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.context.view_layer.update()
        try:
            bpy.ops.object.convert(target="MESH")
            print("Converted:", obj.name)
        except Exception as e:
            print("WARNING: Could not convert", obj.name, ":", e)

# Select all mesh objects for export
bpy.ops.object.select_all(action="DESELECT")
mesh_count = 0
for obj in bpy.context.scene.objects:
    if obj.type == "MESH":
        obj.select_set(True)
        mesh_count += 1

print("Mesh objects selected for export:", mesh_count)

if mesh_count == 0:
    raise RuntimeError("No mesh objects available for Mitsuba export")

# Export Mitsuba XML
print("Exporting Mitsuba scene...")
bpy.ops.export_scene.mitsuba(filepath=str(xml_out))

print("Mitsuba export finished")
