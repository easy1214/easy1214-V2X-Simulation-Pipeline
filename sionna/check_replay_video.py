"""Read the MP4 video sample table without loading the frame payload into RAM."""

import argparse
import hashlib
import json
from pathlib import Path
import struct


def boxes(stream,start,end):
    while start+8<=end:
        stream.seek(start)
        size,kind = struct.unpack(">I4s",stream.read(8))
        header = 8
        if size==1:
            size, = struct.unpack(">Q",stream.read(8))
            header = 16
        elif size==0:
            size = end-start
        if size<header or start+size>end:
            raise ValueError(f"Malformed MP4 box {kind!r}")
        yield kind,(start+header,start+size)
        start += size


def payload(stream,extent):
    start,end = extent
    if end-start>1024*1024:
        raise ValueError("Unexpected metadata size")
    stream.seek(start)
    return stream.read(end-start)


def inspect_video(path):
    with path.open("rb") as stream:
        top = dict(boxes(stream,0,path.stat().st_size))
        for kind,trak in boxes(stream,*top[b"moov"]):
            if kind!=b"trak":
                continue
            media = dict(boxes(stream,*dict(boxes(stream,*trak))[b"mdia"]))
            if payload(stream,media[b"hdlr"])[8:12]!=b"vide":
                continue
            header = payload(stream,media[b"mdhd"])
            timescale,duration = (struct.unpack_from(">IQ",header,20) if header[0]==1
                                else struct.unpack_from(">II",header,12))
            table = dict(boxes(stream,*dict(boxes(stream,*media[b"minf"]))[b"stbl"]))
            count, = struct.unpack_from(">I",payload(stream,table[b"stsz"]),8)
            timing = list(struct.iter_unpack(">II",payload(stream,table[b"stts"])[8:]))
            if sum(n for n,_ in timing)!=count or sum(n*dt for n,dt in timing)!=duration:
                raise ValueError("Inconsistent MP4 sample timing")
            desc = payload(stream,table[b"stsd"])
            width,height = struct.unpack_from(">HH",desc,40)
            return dict(width=width,height=height,codec=desc[12:16].decode("ascii"),
                        frames=count,fps=count*timescale/duration,duration_s=duration/timescale,
                        constant_frame_spacing=len({dt for _,dt in timing})==1)
    raise ValueError("No MP4 video track found")


def check_video(path,width,height,count):
    info = inspect_video(path)
    if (info["width"],info["height"],info["codec"],info["frames"],info["fps"],info["duration_s"],
            info["constant_frame_spacing"]) != (width,height,"avc1",count,20.,count/20,True):
        raise ValueError(f"Unexpected media properties: {info}")
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda:stream.read(1024*1024),b""):
            digest.update(block)
    return dict(info,sha256=digest.hexdigest())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video",type=Path)
    p.add_argument("width",type=int)
    p.add_argument("height",type=int)
    p.add_argument("count",type=int)
    args = p.parse_args()
    print(json.dumps(check_video(args.video,args.width,args.height,args.count),indent=2))
