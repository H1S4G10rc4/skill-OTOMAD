"""Rebuild a mix from the original recording and edited buses. Encode, meter and mux."""
import argparse
import json
from pathlib import Path
from otomad import run, SR


def measure(path):
    _, log = run("-i", path.resolve(), "-map", "0:a:0", "-af",
                 "ebur128=peak=true:framelog=verbose", "-f", "null", "-")
    if "Summary:" not in log:
        raise RuntimeError("FFmpeg ebur128 unavailable")
    return log.rsplit("Summary:", 1)[1].strip()


def mix(planfile, folder, out, drive, voice, dry):
    plan = json.loads(planfile.read_text(encoding="utf-8-sig"))
    cues = json.loads((folder/"cues.json").read_text(encoding="utf-8-sig"))
    samples = round(cues["report"]["seconds"] * SR)
    delay = round(plan.get("intro_s", 0)*SR)
    parts = sorted({e["part"] for e in plan["events"]})
    if not set(parts) <= {"sing","answer","perc","raw","talk"} or not parts:
        raise ValueError("Invalid part list")
    if parts != sorted({c["part"] for c in cues["cues"]}) or len(plan["events"]) != len(cues["cues"]):
        raise ValueError("Re-render after changes to plan")
    args = ["-i", (planfile.parent/plan["music"]).resolve()]
    graph = [f"[0:a:0]aresample={SR},aformat=sample_fmts=fltp:channel_layouts=stereo,"
             f"adelay={delay}S:all=1,volume={float(plan.get('music_db',0))}dB,"
             f"apad=whole_len={samples},atrim=end_sample={samples}[b0]"]
    for i, part in enumerate(parts, 1):
        args.extend(["-i", (folder/(part+".wav")).resolve()])
        fx = "anull"
        if part in ("sing","talk","answer"):
            fx = f"volume={voice}dB"
            if not dry:
                fx += (",highpass=f=78,equalizer=f=290:t=q:w=1:g=-1.6,"
                       "equalizer=f=2700:t=q:w=1:g=1.6,"
                       "acompressor=threshold=0.16:ratio=2:attack=12:release=90:makeup=1.12")
        graph.append(f"[{i}:a:0]{fx}[b{i}]")
    buses = "".join(f"[b{i}]" for i in range(len(parts)+1))
    graph.append(f"{buses}amix=inputs={len(parts)+1}:duration=first:normalize=0,"
                 f"volume={drive}dB,alimiter=limit=0.82:attack=5:release=70:level=0:latency=1,"
                 f"apad=whole_len={samples},atrim=end_sample={samples}[print]")
    out.mkdir(parents=True, exist_ok=False)
    wav, mp3 = out/"master.wav", out/"master.mp3"
    run("-n", *args, "-filter_complex", ";".join(graph), "-map","[print]",
        "-map_metadata","-1", "-ar",SR,"-c:a","pcm_s24le",wav.resolve())
    run("-n","-i",wav.resolve(),"-map","0:a:0","-map_metadata","-1",
        "-c:a","libmp3lame","-b:a","320k",mp3.resolve())
    report = "\n\n".join(p.name+"\n"+measure(p) for p in (wav,mp3))
    (out/"meter.txt").write_text(report, encoding="utf-8")
    print(report)


def mux(movie, wav, out):
    run("-n", "-i", movie.resolve(), "-i", wav.resolve(), "-map", "0:v:0", "-map", "1:a:0",
        "-map_metadata","-1","-c:v","copy","-c:a","aac","-b:a","320k","-movflags","+faststart",out.resolve())
    _, log = run("-v","error","-i",out.resolve(),"-map","0:v:0","-map","0:a:0","-f","null","-")
    if log.strip():
        raise ValueError(log[-500:])
    print(measure(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action",required=True)
    a = actions.add_parser("mix")
    for name in ("plan","stems","out"):
        a.add_argument(name,type=Path)
    a.add_argument("--drive",type=float,default=0,help="Gain in dB before peak limiting")
    a.add_argument("--voice",type=float,default=0,help="Gain in dB on talk, sing and answer")
    a.add_argument("--dry",action="store_true",help="Bypass voice EQ and compression")
    a = actions.add_parser("mux")
    for name in ("movie","wav","out"):
        a.add_argument(name,type=Path)
    opt = parser.parse_args()
    if opt.action == "mix":
        mix(opt.plan,opt.stems,opt.out,opt.drive,opt.voice,opt.dry)
    else:
        mux(opt.movie,opt.wav,opt.out)
