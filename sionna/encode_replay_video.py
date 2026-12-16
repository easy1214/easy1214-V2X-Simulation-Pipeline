"""Use the existing Blender VSE and bundled FFmpeg to encode or check an RGB replay."""

import argparse
from pathlib import Path
import sys

import bpy


def scene_setup(width,height):
    scene = bpy.context.scene
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.fps = 20
    scene.render.fps_base = 1.
    scene.render.use_sequencer = True
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    return scene,scene.sequence_editor_create().sequences


def encode(args):
    width,height = args.size
    scene,strips = scene_setup(width*len(args.images),height)
    for i,folder in enumerate(args.images):
        expected = [folder/f"{f:06d}.png" for f in range(args.count)]
        if sorted(folder.glob("*.png"))!=expected:
            raise ValueError(f"Image sequence is incomplete: {folder}")
        strip = strips.new_image(f"Model {i}",str(expected[0]),channel=i+1,frame_start=1)
        for path in expected[1:]:
            strip.elements.append(path.name)
        strip.frame_final_duration = args.count
        strip.transform.offset_x = width*(i-(len(args.images)-1)/2)
        strip.blend_type = "ALPHA_OVER"
    if not bpy.app.build_options.codec_ffmpeg:
        raise RuntimeError("Blender was built without FFmpeg")
    print(f"Encoder Blender {bpy.app.version_string} / FFmpeg {bpy.app.ffmpeg.avcodec_version_string}",
          flush=True)
    scene.frame_start,scene.frame_end = 1,args.count
    scene.render.image_settings.file_format = "FFMPEG"
    ffmpeg = scene.render.ffmpeg
    ffmpeg.format = "MPEG4"
    ffmpeg.codec = "H264"
    ffmpeg.constant_rate_factor = "HIGH"
    ffmpeg.ffmpeg_preset = "GOOD"
    scene.render.filepath = str(args.output.resolve())
    bpy.ops.render.render(animation=True)


def decode(args):
    scene,strips = scene_setup(*args.size)
    strip = strips.new_movie("Decoded video",str(args.video.resolve()),channel=1,frame_start=1)
    args.output.mkdir(parents=True,exist_ok=False)
    scene.render.image_settings.file_format = "PNG"
    for index in args.indices:
        if index<0 or index>=strip.frame_duration:
            raise ValueError(f"Requested index outside decoded video: {index}")
        scene.frame_set(index+1)
        scene.render.filepath = str((args.output/f"{index:06d}.png").resolve())
        bpy.ops.render.render(write_still=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command",required=True)
    p = commands.add_parser("encode")
    p.add_argument("output",type=Path)
    p.add_argument("images",type=Path,nargs="+")
    p.add_argument("--size",type=int,nargs=2,required=True)
    p.add_argument("--count",type=int,required=True)
    p = commands.add_parser("decode")
    p.add_argument("video",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--size",type=int,nargs=2,required=True)
    p.add_argument("--indices",type=int,nargs="+",required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    {"encode":encode,"decode":decode}[args.command](args)


if __name__=="__main__":
    main()
