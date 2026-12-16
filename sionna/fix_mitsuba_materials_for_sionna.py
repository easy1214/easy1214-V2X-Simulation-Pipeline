import re
import sys
from pathlib import Path

if len(sys.argv) < 3:
    print("Usage: python fix_mitsuba_materials_for_sionna.py <input_mitsuba.xml> <output_sionna.xml>")
    sys.exit(1)

src = Path(sys.argv[1]).expanduser().resolve()
dst = Path(sys.argv[2]).expanduser().resolve()

text = src.read_text()

# Remove existing Blender/Mitsuba material definitions
text = re.sub(r'\n?\s*<bsdf[\s\S]*?</bsdf>\s*', '\n', text)

radio_materials = '''
    <bsdf type="itu-radio-material" id="mat-itu_concrete">
        <string name="type" value="concrete"/>
        <float name="thickness" value="0.1"/>
    </bsdf>

    <bsdf type="itu-radio-material" id="mat-itu_very_dry_ground">
        <string name="type" value="very_dry_ground"/>
        <float name="thickness" value="0.1"/>
    </bsdf>

    <bsdf type="itu-radio-material" id="mat-itu_wet_ground">
        <string name="type" value="wet_ground"/>
        <float name="thickness" value="0.1"/>
    </bsdf>

    <bsdf type="itu-radio-material" id="mat-itu_wood">
        <string name="type" value="wood"/>
        <float name="thickness" value="0.1"/>
    </bsdf>

'''

text = re.sub(r'(<scene[^>]*>\s*)', r'\1\n' + radio_materials, text, count=1)

def choose_material(shape_block: str) -> str:
    block = shape_block.lower()

    if "building" in block:
        return "mat-itu_concrete"
    if "road" in block or "path" in block or "footway" in block:
        return "mat-itu_very_dry_ground"
    if "water" in block:
        return "mat-itu_wet_ground"
    if "forest" in block or "vegetation" in block:
        return "mat-itu_wood"

    return "mat-itu_concrete"

def replace_shape_material(match):
    block = match.group(0)
    mat_id = choose_material(block)

    if '<ref ' in block:
        block = re.sub(
            r'<ref id="[^"]+" name="bsdf"/>',
            f'<ref id="{mat_id}" name="bsdf"/>',
            block
        )
    else:
        block = block.replace(
            '</shape>',
            f'        <ref id="{mat_id}" name="bsdf"/>\n    </shape>'
        )

    return block

text = re.sub(
    r'<shape type="ply"[\s\S]*?</shape>',
    replace_shape_material,
    text
)

dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(text)

print("Created:", dst)
print("Input:", src)
print("Material mapping applied:")
print("- buildings  -> concrete")
print("- roads/path -> very_dry_ground")
print("- water      -> wet_ground")
print("- vegetation -> wood")
