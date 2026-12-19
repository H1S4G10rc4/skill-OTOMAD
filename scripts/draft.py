"""Generate a rough single-line MIDI from a fixed-tempo lead or short loop."""
from pathlib import Path
import argparse
import json
import numpy as np
from otomad import read
from score import encode


def transcribe(file, bpm, start=0, beats=16, step=.25, low=53, high=88):
    if not (0 < bpm <= 500 and 0 < beats <= 4096 and 0 <= start and
            0.04 <= step <= beats and 24 <= low < high <= 105):
        raise ValueError("Check tempo, range and grid")
    sr, nfft = 12000, 8192
    x = read(file, start, beats*60/bpm, rate=sr).mean(axis=1)
    size = min(2400,max(640,round(sr*step*60/bpm)))
    win = np.hanning(size)
    padded = np.pad(x, size//2+1)
    pitches = np.arange(low,high+1)
    base = 440*2.**((pitches-69)/12)
    freqs = np.fft.rfftfreq(nfft,1/sr)
    rows, power, scores = [], [], []
    grid = np.arange(0, beats-1e-8, step)
    for beat in grid:
        center = round((beat+min(step, beats-beat)*.5)*60*sr/bpm)
        spec = abs(np.fft.rfft(padded[center:center+size]*win,nfft))
        values = sum(weight*np.interp(base*k, freqs, spec, right=0)
                     for k,weight in [(1,1),(2,.38),(3,.24),(4,.1)])
        power.append(float(values.max()))
        scores.append(values)
    gate = max(1e-6, np.percentile(power,95)*.065)
    for beat,level,values in zip(grid,power,scores):
        if level < gate:
            continue
        note = int(pitches[np.argmax(values)])
        dur = min(step,beats-beat)
        if rows and rows[-1][2]==note and abs(sum(rows[-1][:2])-beat)<1e-7:
            rows[-1][1] += dur
        else:
            rows.append([float(beat),float(dur),note])
    if not rows:
        raise ValueError("No melody detected. Check the selected interval and channel mix.")
    return {"tempos":[[0,bpm]],"tracks":[{"name":"LeadDraft","notes":rows}],
            "recording_start_s":start, "grid_beats":step}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("folder",type=Path)
    p.add_argument("--bpm",type=float,required=True)
    p.add_argument("--start",type=float,default=0)
    p.add_argument("--beats",type=float,default=16)
    p.add_argument("--step",type=float,default=.25)
    p.add_argument("--low",type=int,default=53)
    p.add_argument("--high",type=int,default=88)
    a=p.parse_args()
    data=transcribe(a.source,a.bpm,a.start,a.beats,a.step,a.low,a.high)
    binary=encode(data)
    a.folder.mkdir(parents=True,exist_ok=False)
    (a.folder/"draft.mid").write_bytes(binary)
    (a.folder/"draft.json").write_text(json.dumps(data,indent=2),encoding="utf-8")
    print("Single-line draft. Review rhythm, rests, re-attacks, octave and harmony by ear.")
