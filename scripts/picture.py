"""Draft an image-based cue animatic with a constant frame rate and no audio."""
import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import subprocess

from PIL import Image, ImageOps, ImageEnhance
from otomad import ffmpeg


def render(cuesfile, artfile, out, width=1280, fps=60):
    spec = json.loads(artfile.read_text(encoding="utf-8-sig"))
    timeline = json.loads(cuesfile.read_text(encoding="utf-8-sig"))
    cues = sorted(timeline["cues"], key=lambda x: x["start_s"])
    height = width*9//16
    if width % 32 or width < 320 or not 1 <= fps <= 120:
        raise ValueError("Choose a multiple of 32 px and 1–120 fps")
    if out.exists():
        raise FileExistsError(out)
    count = math.ceil(timeline["report"]["seconds"]*fps)
    images = spec["images"]
    back = spec["background"]
    for cue in cues:
        cue["image"] = images.get(cue["cut"],images.get(cue["part"],back))
    for name in {back, *(c["image"] for c in cues)}:
        with Image.open(artfile.parent/name) as im:
            im.verify()

    @lru_cache(maxsize=20)
    def tile(name,w,h):
        with Image.open(artfile.parent/name) as source:
            return ImageOps.fit(ImageOps.exif_transpose(source).convert("RGB"),(w,h),Image.Resampling.LANCZOS)

    full = tile(back,width,height)
    args = [ffmpeg(),"-nostdin","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24",
            "-s", f"{width}x{height}", "-r",str(fps),"-i","pipe:0","-an","-c:v","libx264",
            "-preset","veryfast","-crf","17","-pix_fmt","yuv420p",str(out.resolve())]
    active, pos = [], 0
    with subprocess.Popen(args,stdin=subprocess.PIPE) as p:
        for frame in range(count):
            t = frame/fps
            while pos < len(cues) and round(cues[pos]["start_s"]*fps) <= frame:
                active.append(cues[pos])
                pos += 1
            active = [c for c in active if frame < max(round(c["end_s"]*fps),round(c["hit_s"]*fps)+1)]
            leads = [c for c in active if c["part"] in ("talk","raw","sing")]
            main = leads[-1] if leads else None
            canvas = full.copy()
            if main:
                hit = max([main["hit_s"]]+[s for s,_ in main["notes_s"][1:] if s <= t]
                          +[s for _,s in main.get("warp_s",[]) if s <= t])
                age = t-hit
                zoom = .085*math.exp(-age*22) if age>=0 and main["part"]!="raw" else 0
                src = tile(main["image"],width,height)
                if zoom > .002:
                    dx,dy = int(width*zoom/2),int(height*zoom/2)
                    src = src.resize((width,height),Image.Resampling.BILINEAR,box=(dx,dy,width-dx,height-dy))
                canvas = src.copy()
            sides = [c for c in active if c is not main]
            used = set()
            for i,c in enumerate(reversed(sides[-4:])):
                w,h = width//3,height//3
                x = width-w if c["pan"]>0 or (c["pan"]==0 and i%2) else 0
                x,y = next(slot for slot in [(x,height-h),(x,0),(width-w-x,height-h),(width-w-x,0)] if slot not in used)
                used.add((x,y))
                src = tile(c["image"],w,h)
                if c["part"]=="perc":
                    src=ImageEnhance.Color(src).enhance(1.6)
                canvas.paste(src,(x,y))
            p.stdin.write(canvas.tobytes())
        p.stdin.close()
        if p.wait():
            raise RuntimeError("Video encode failed")
    print(f"{count} frames, {fps} fps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cues","images","out"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--width",type=int,default=1280)
    parser.add_argument("--fps",type=int,default=60)
    args=parser.parse_args()
    render(args.cues,args.images,args.out,args.width,args.fps)
