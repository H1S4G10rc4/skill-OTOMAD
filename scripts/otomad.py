"""Local helpers for beat mapping, auditioning, voice arrangement and metering."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from scipy import signal, ndimage
from scipy.io import wavfile

SR = 48000


def ffmpeg():
    exe = os.environ.get("FFMPEG_BINARY") or shutil.which("ffmpeg")
    if not exe:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    return exe


def run(*args):
    cmd = [ffmpeg(), "-nostdin", "-hide_banner", "-nostats", "-xerror", *map(str, args)]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    log = p.stderr.decode("utf-8", "replace")
    if p.returncode:
        raise ValueError(log[-1200:])
    return p.stdout, log


def read(path, start=0, duration=None, rate=SR):
    if not path.is_file():
        raise ValueError(f"Missing input: {path}")
    seek = ["-ss", start] if start else []
    limit = ["-t", duration] if duration is not None else []
    data, _ = run("-v", "error", *seek, "-i", path.resolve(), *limit, "-map", "0:a:0",
                  "-ar", rate, "-ac", 2, "-f", "f32le", "-")
    x = np.frombuffer(data, "<f4").reshape(-1, 2)
    if len(x) == 0 or not np.isfinite(x).all():
        raise ValueError(f"Empty or non-finite audio: {path} at {start}")
    if duration is not None and len(x) < round(duration * rate) - 4:
        raise ValueError(f"Insufficient audio: {path} at {start} for {duration}s")
    return x


def save(path, x):
    if not np.isfinite(x).all():
        raise ValueError("Non-finite mix")
    with path.open("xb") as f:
        wavfile.write(f, SR, x.astype("<f4"))


def scan(path):
    # Positive spectral flux at 5 ms intervals. Keep channels separate.
    x = read(path, rate=12000)
    chunk = 60
    n = len(x) // chunk
    if n < 1200:
        raise ValueError("Choose at least six seconds of music")
    rms = np.sqrt(np.mean(x[:n*chunk].reshape(n, -1)**2, axis=1))
    quiet = float(rms.max()) * .025
    if quiet < 1e-7:
        raise ValueError("Silent music")
    pieces = []
    for i in range(0, n, 2000):
        y = x[i*chunk:i*chunk+2000*chunk+420]
        frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, ((0,480),(0,0))),480,axis=0)[::chunk][:min(2000,n-i)]
        mag = np.abs(np.fft.rfft(frames*np.hanning(480), axis=2))
        pieces.append(np.log1p(mag*3).mean(1).astype("f"))
    flux = np.maximum(0, np.diff(np.vstack(pieces), axis=0)).mean(1)
    flux = np.pad(flux, (4,0))[:n]
    flux = np.maximum(0,flux-ndimage.uniform_filter1d(flux,81))
    ac = signal.correlate(flux,flux,mode="full",method="fft")[n-1:]
    lags = [k for k in signal.find_peaks(ac)[0] if 46 <= k <= 200]
    candidates = []
    for lag in sorted(lags,key=lambda k:-ac[k])[:6]:
        # refine over a long window, then estimate phase on a circular grid
        guesses = np.arange(lag-.75,lag+.751,.025)
        peaks = np.flatnonzero(flux > np.percentile(flux,80))
        def phase(period):
            indexes = np.rint((peaks % period)*120/period).astype(int)%120
            hist = np.bincount(indexes,weights=flux[peaks],minlength=120)
            return ndimage.gaussian_filter1d(hist,2,mode="wrap")
        p = max(guesses,key=lambda t:phase(t).max())
        candidates.append(dict(bpm=round(12000/p,3),pulse_phase_s=round(phase(p).argmax()*p/24000,4),
                               periodicity=round(float(ac[lag]/max(ac[0],1e-12)),3)))
    return dict(seconds=round(len(x)/12000,5),first_sound_s=float(np.argmax(rms>quiet))*.005,
                candidates=candidates,warning="Check half/double tempo, pickup, actual downbeat and drift by ear.")


def match_repeat(path, source_s, duration_s, from_s, to_s, rate=12000):
    """Locate another use of the same recording with level-independent stereo correlation."""
    if not all(map(math.isfinite,(source_s,duration_s,from_s,to_s))) or not (
            source_s >= 0 and duration_s >= .15 and 0 <= from_s < to_s):
        raise ValueError("Check reference, duration (>= 0.15 s) and search interval")
    ref = read(path,source_s,duration_s,rate).astype("float64")
    area = read(path,from_s,to_s-from_s,rate).astype("float64")
    n = len(ref)
    if len(area) < n:
        raise ValueError("Search interval must contain the full reference")
    ref -= ref.mean(axis=0)
    power = np.sum(ref**2)
    if power < 1e-10:
        raise ValueError("Silent reference")
    dot = sum(signal.correlate(y,x,mode="valid",method="fft")
              for y,x in zip(area.T,ref.T))
    def window_sum(x):
        c = np.r_[0.,np.cumsum(x)]
        return c[n:]-c[:-n]
    energy = sum(window_sum(y*y) - window_sum(y)**2/n for y in area.T)
    corr = dot / np.sqrt(power*np.maximum(1e-10,energy))
    # Suppress the source itself, including starts that overlap it.
    seconds = from_s+np.arange(len(corr))/rate
    valid = (abs(seconds-source_s) >= n/rate-1e-8) & (energy > 1e-10)
    if not valid.any():
        raise ValueError("No separate non-silent search window")
    top = int(np.argmax(np.where(valid,abs(corr),-1)))
    other = valid & (abs(seconds-seconds[top]) > .08)
    return dict(reference_s=source_s,match_s=float(seconds[top]),offset_s=float(seconds[top]-source_s),
                correlation=float(corr[top]),
                runner_up_abs=float(abs(corr[other]).max()) if other.any() else None,
                warning="Candidate only. Check a second phrase and listen. A negative value means inverted polarity.")


def clock(plan):
    marks = plan.get("anchors")
    if marks is None:
        b = float(plan["bpm"])
        t = float(plan["first_beat"])
        if b <= 0:
            raise ValueError("bpm must be positive")
        marks = [[0,t],[1,t+60/b]]
    a = np.asarray(marks,dtype=float)
    if a.ndim != 2 or a.shape[0]<2 or a.shape[1]!=2 or not np.isfinite(a).all() or np.any(np.diff(a,axis=0)<=0):
        raise ValueError("Need increasing [beat, music_seconds] anchors")
    intro = float(plan.get("intro_s",0))
    if intro < 0:
        raise ValueError("Negative intro")
    def sec(beat):
        i = max(0,min(len(a)-2,np.searchsorted(a[:,0],beat)-1))
        u,v = a[i]
        w,z = a[i+1]
        return float(intro+v+(beat-u)*(z-v)/(w-u))
    return sec


def fade(x):
    m = min(len(x)//4, int(.003*SR))
    n = min(len(x)//3, int(.012*SR))
    x = x.copy()
    x[:m] *= np.linspace(0,1,m)[:,None]
    if n:
        x[-n:] *= np.linspace(1,0,n)[:,None]
    return x


def match(x, db):
    # RMS near a voiced segment, shared stereo gain preserves binaural placement
    levels = np.sqrt(np.maximum(0,ndimage.uniform_filter1d((x*x).mean(1),960)))
    ref = np.percentile(levels,87)
    if ref < 1e-6:
        raise ValueError("Silent cut or excessive leading/trailing silence")
    return x * (10**(float(db)/20)/ref)


def fit(x, n, attack):
    if n == len(x):
        return x
    k = min(int(attack*SR),n//3,len(x)//3)
    v = x[k:]
    size = n-k
    hop = min(600,len(v)//4,size//4)
    # Synchronous overlap-add. Shared offset for both channels.
    if hop < 64:
        return signal.resample(x,n,axis=0)
    y = np.zeros((size+hop*2,x.shape[1]),dtype="f")
    w = (.5-.5*np.cos(np.arange(hop)*np.pi/hop))[:,None]
    y[:2*hop] = v[:2*hop]
    for j in range(hop,size,hop):
        mid = round((len(v)-2*hop)*min(1,j/max(1,size-2*hop)))
        lo,hi = max(0,mid-300), min(len(v)-2*hop,mid+300)
        buf = v[lo:hi+hop:3].mean(1)
        target = y[j:j+hop:3].mean(1)
        cs = np.r_[0,np.cumsum(buf**2)]
        energy = cs[len(target):]-cs[:-len(target)]
        scores = np.correlate(buf,target)/np.sqrt(np.maximum(energy,0)+1e-8)
        i = min(hi,lo+3*int(np.argmax(scores)))
        y[j:j+hop] += (v[i:i+hop]-y[j:j+hop])*w
        y[j+hop:j+2*hop] = v[i+hop:i+2*hop]
    return np.concatenate([x[:k],y[:size]])


def warp(x, n, attack, marks, key, warnings):
    """Stretch between sample anchors. Keep both sides of each join in the original waveform."""
    bounds = [(0,0), *marks, (len(x),n)]
    chunks = []
    for (u,a),(v,b) in zip(bounds,bounds[1:]):
        if min(v-u,b-a) < round(.02*SR):
            raise ValueError(f"Check warp order or intervals under 20 ms for {key}")
        ratio = (b-a)/(v-u)
        if not .60 <= ratio <= 1.75:
            warnings.append(f"Audition local stretch: {key} at {u/SR:.3f}s x{ratio:.2f}")
        src = x[u:v]
        y = fit(src,b-a,attack).copy()
        edge = min(round(.004*SR),len(src)//4,len(y)//4)
        w = (.5-.5*np.cos(np.linspace(0,np.pi,edge)))[:,None]
        y[-edge:] += (src[-edge:]-y[-edge:])*w
        chunks.append(y)
    return np.concatenate(chunks)


def sing(x, changes, amount, attack):
    """Harmonic resynthesis for whispers. A voiced lead can instead use dedicated F0 editing."""
    mono = x[:,np.argmax((x*x).mean(0))]
    width, step = 1200, 144
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(mono,width//2),width)[::step]
    spec = abs(np.fft.rfft(frames*np.hanning(width),axis=1))
    env = ndimage.gaussian_filter1d(spec,2.6,axis=1)
    hz = np.zeros(len(x))
    for index,note in changes:
        if not 30 <= note <= 100:
            raise ValueError("Check MIDI note (supported range 30–100)")
        hz[index:] = 440*2**((note-69)/12)
    time = np.arange(len(x))/SR
    phase = np.cumsum(hz*(1-.025*np.exp(-175*time)+.0028*np.sin(time*34)))/SR
    f = hz[::step]
    ticks = np.arange(len(f))
    carrier = np.zeros(len(x))
    for j in range(1,min(64,1+int(5600/f.min()))):
        u = np.minimum(598,j*f*width/SR)
        k = u.astype(int)
        a = (env[ticks,k]*(1-u+k)+env[ticks,k+1]*(u-k))*(j*f<6000)/j**.26
        carrier += np.sin(2*np.pi*j*(phase+.053*j))*np.interp(time,ticks*step/SR,a)
    y = match(carrier[:,None],-12)
    wet = np.clip(time/max(.001,attack),0,1)[:,None]*amount
    return match(x,-12)*(1-.70*wet)+np.tanh(y)*wet


def arrange(file, dest, reel):
    plan = json.loads(file.read_text(encoding="utf-8-sig"))
    dest.mkdir(parents=True,exist_ok=True)
    def local(name):
        return (file.parent / name).resolve()
    def clip(key):
        name,start,end = plan["cuts"][key]
        path = local(name)
        if start < 0 or end-start < .02:
            raise ValueError(f"Bad cut {key}")
        for banned,lo,hi in plan.get("exclude",[]):
            if local(banned)==path and start<hi and end>lo:
                raise ValueError(f"Excluded range in {key}")
        return read(path,start,end-start), (str(path),start,end)
    if reel:
        pieces,labels = [],[]
        offset = 0
        for key in plan["cuts"]:
            x,_ = clip(key)
            pieces.extend([fade(match(x,-16)),np.zeros((12000,2),"f")])
            labels.append(dict(id=key,start_s=offset/SR))
            offset += len(x)+12000
        save(dest/"reel.wav",np.concatenate(pieces))
        with (dest/"reel.json").open("x",encoding="utf-8") as f:
            json.dump(labels,f,ensure_ascii=False,indent=2)
        return dict(cuts=len(labels))
    sec = clock(plan)
    intro = round(plan.get("intro_s",0)*SR)
    music = read(local(plan["music"]))
    total = intro+len(music)+round(plan.get("tail_s",0)*SR)
    if total < intro+len(music):
        raise ValueError("Negative tail")
    mix = np.zeros((total,2),"f")
    mix[intro:intro+len(music)] = music*10**(plan.get("music_db",0)/20)
    del music
    defaults = dict(talk=-15,sing=-15,answer=-21,perc=-23,raw=-18)
    cues,used,warnings = [],Counter(),[]
    groups = {}
    for event in plan["events"]:
        groups.setdefault(event["part"],[]).append(event)
    if not groups:
        raise ValueError("No events")
    if set(groups)-set(defaults):
        raise ValueError("Unknown part")
    for part,events in groups.items():
        bus = np.zeros_like(mix)
        for event in events:
            key = event["cut"]
            x,identity = clip(key)
            used[identity]+=1
            if "beat" in event:
                b = event["beat"]
                start,end = sec(b),sec(b+event["beats"])
            else:
                start = event["at_s"]
                end = start+event.get("length_s",len(x)/SR)
            advance = event.get("early_ms",0)/1000
            i = round((start-advance)*SR)
            n = round(end*SR)-i
            if i < 0 or n < .02*SR or i+n>total:
                raise ValueError(f"Check timing for {key} at {start}s")
            attack = event.get("attack_ms",29)/1000
            if advance < 0 or attack<0:
                raise ValueError("Negative articulation time")
            sync = event.get("fit","stretch" if part=="sing" or "warp" in event else "natural")
            marks = []
            if "warp" in event:
                if "beat" not in event or sync!="stretch" or not event["warp"]:
                    raise ValueError("warp requires beat, beats and stretch")
                for source_s, delta in event["warp"]:
                    if not 0 < delta < event["beats"]:
                        raise ValueError(f"Interior beat required for {key}")
                    marks.append((round(source_s*SR),round(sec(b+delta)*SR)-i))
                x = warp(x,n,attack,marks,key,warnings)
            elif sync=="stretch":
                if not .54<n/len(x)<1.85:
                    warnings.append(f"Audition stretch: {key} x{n/len(x):.2f}")
                x = fit(x,n,attack)
            elif sync=="natural":
                if len(x)>n+1:
                    warnings.append(f"Check truncated ending: {key} at {start:.3f}s")
                x = x[:n]
            else:
                raise ValueError("fit must be natural or stretch")
            changes=[]
            if part=="sing":
                if "beat" not in event:
                    raise ValueError("sing requires beat timing")
                last = -1
                for j,(delta,note) in enumerate(event["notes"]):
                    ix = 0 if j==0 else round(sec(b+delta)*SR)-i
                    if (not j and delta!=0) or delta<=last or ix>=len(x):
                        raise ValueError(f"Bad note position for {key}")
                    changes.append((ix,note))
                    last=delta
                wet = event.get("wet",.64)
                if not changes or not 0<=wet<=1:
                    raise ValueError("Check notes and wet")
                x=sing(x,changes,wet,attack)
            pan=event.get("pan",0)
            if not -1<=pan<=1:
                raise ValueError("pan outside [-1,1]")
            x=fade(match(x,event.get("db",defaults[part])))
            x*=np.sqrt([1-pan,1+pan])
            bus[i:i+len(x)]+=x
            cues.append(dict(cut=key,part=part,start_s=i/SR,hit_s=start,end_s=(i+len(x))/SR,
                             pan=pan,notes_s=[[(i+j)/SR,m] for j,m in changes],
                             warp_s=[[u/SR,(i+j)/SR] for u,j in marks]))
        save(dest/(part+".wav"),bus)
        mix+=bus
    peak=float(abs(mix).max())
    gain=min(1,.85/max(peak,1e-9))
    save(dest/"preview.wav",mix*gain)
    report=dict(seconds=total/SR,events=len(cues),distinct_ranges=len(used),
                preview_gain_db=20*math.log10(gain),warnings=warnings,
                reused=[dict(source=k,count=n) for k,n in used.most_common() if n>1])
    with (dest/"cues.json").open("x",encoding="utf-8") as f:
        json.dump(dict(report=report,cues=sorted(cues,key=lambda c:c["start_s"])),f,ensure_ascii=False,indent=2)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    actions=parser.add_subparsers(dest="command",required=True)
    repeat=actions.add_parser("repeat",help="Locate a repeated excerpt in the same recording")
    repeat.add_argument("file",type=Path)
    for field in ("source_s","duration_s","from_s","to_s"):
        repeat.add_argument(field,type=float)
    for cmd in ("scan","reel","render","meter"):
        p=actions.add_parser(cmd)
        p.add_argument("file",type=Path)
        if cmd in ("render","reel"):
            p.add_argument("dest",type=Path)
    args=parser.parse_args()
    if args.command=="repeat":
        print(json.dumps(match_repeat(args.file,args.source_s,args.duration_s,args.from_s,args.to_s),indent=2))
        return
    if args.command=="meter":
        _,log=run("-i",args.file.resolve(),"-map","0:a:0","-af","ebur128=peak=true:framelog=verbose","-f","null","-")
        print(log.split("Summary:")[-1].strip())
        return
    result=scan(args.file) if args.command=="scan" else arrange(args.file,args.dest,args.command=="reel")
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    try:
        main()
    except (ValueError,KeyError,OSError,ImportError) as e:
        sys.exit(f"otomad: {e}")
