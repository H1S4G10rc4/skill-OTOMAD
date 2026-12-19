"""Read, write and audition guide MIDI. Beats are quarter notes from MIDI tick zero."""
import argparse
from collections import defaultdict, deque
import io
import json
import math
from pathlib import Path

import mido


def read(path):
    mid = mido.MidiFile(filename=str(path))
    if mid.type == 2 or mid.ticks_per_beat <= 0:
        raise ValueError("Use a synchronous type 0/1 MIDI with PPQ timing")
    ppq = mid.ticks_per_beat
    tempos, meters, tracks, issues = {}, {}, [], []
    for index, track in enumerate(mid.tracks):
        tick, pending, notes = 0, defaultdict(deque), []
        for msg in track:
            tick += msg.time
            beat = tick / ppq
            if msg.type == "set_tempo":
                tempos[beat] = mido.tempo2bpm(msg.tempo)
            elif msg.type == "time_signature":
                meters[beat] = [msg.numerator, msg.denominator]
            elif msg.type in ("note_on", "note_off"):
                key = msg.channel, msg.note
                if msg.type == "note_on" and msg.velocity:
                    pending[key].append((tick, msg.velocity))
                elif pending[key]:
                    t, v = pending[key].popleft()
                    if t < tick:
                        notes.append([t/ppq, (tick-t)/ppq, msg.note, v, msg.channel])
                    else:
                        issues.append([index, tick, "zero duration"])
                else:
                    issues.append([index, tick, "unpaired note off"])
        if any(pending.values()):
            issues.append([index, tick, "unclosed notes"])
        if notes:
            tracks.append(dict(name=track.name or f"track{index}", source_index=index, notes=sorted(notes)))
    tempos.setdefault(0, 120)
    meters.setdefault(0, [4, 4])
    return dict(ppq=ppq, tempos=[[b, v] for b, v in sorted(tempos.items())],
                meters=[[b, *v] for b, v in sorted(meters.items())], tracks=tracks, issues=issues)


def encode(data):
    ppq = data.get("ppq", 960)
    if not isinstance(ppq, int) or not 1 <= ppq <= 32767:
        raise ValueError("Invalid PPQ")
    mid = mido.MidiFile(type=1, ticks_per_beat=ppq, charset="utf8")

    def tick(beat):
        if not math.isfinite(beat) or beat < 0:
            raise ValueError("Beat must be finite and nonnegative")
        return round(beat*ppq)

    def append_track(name, events):
        track = mid.add_track(name)
        prev = 0
        for t, _, msg in sorted(events, key=lambda row: row[:2]):
            track.append(msg.copy(time=t-prev))
            prev = t

    meta = []
    for b, bpm in data["tempos"]:
        if bpm <= 0 or not 1 <= mido.bpm2tempo(bpm) <= 16777215:
            raise ValueError("Invalid tempo")
        meta.append((tick(b), 0, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm))))
    if not meta or meta[0][0] != 0 or any(y[0] <= x[0] for x,y in zip(meta,meta[1:])):
        raise ValueError("Use increasing tempo positions from beat zero")
    for b, n, d in data.get("meters", [[0,4,4]]):
        meta.append((tick(b), 1, mido.MetaMessage("time_signature", numerator=n, denominator=d)))
    append_track("Conductor", meta)
    if not data["tracks"]:
        raise ValueError("Transcribe at least one track")
    for idx, part in enumerate(data["tracks"]):
        events = []
        if not part["notes"]:
            raise ValueError("Empty part")
        for row in part["notes"]:
            b, dur, note, *extra = row
            v, ch = (extra[0] if extra else 96), (extra[1] if len(extra)>1 else 0)
            start, end = tick(b), tick(b+dur)
            if end <= start or not 1 <= v <= 127 or len(extra)>2:
                raise ValueError(f"Check note {row}")
            events += [(start, 1, mido.Message("note_on", note=note, velocity=v, channel=ch)),
                       (end, 0, mido.Message("note_off", note=note, velocity=0, channel=ch))]
        append_track(part.get("name", f"part{idx}"), events)
    data = io.BytesIO()
    mid.save(file=data)
    return data.getvalue()


def guide(src, out, index):
    import numpy as np
    from scipy.io import wavfile
    mid = mido.MidiFile(filename=str(src))
    if mid.type == 2 or mid.ticks_per_beat <= 0 or not 0 <= index < len(mid.tracks):
        raise ValueError("Check MIDI type and source_index")
    timeline = mido.MidiFile(ticks_per_beat=mid.ticks_per_beat)
    for i, track in enumerate(mid.tracks):
        if i == index:
            timeline.tracks.append(track)
        else:
            # Retain delta times without sounding the other tracks.
            timeline.tracks.append(mido.MidiTrack(
                msg if msg.is_meta else mido.MetaMessage("text", time=msg.time) for msg in track))
    now, rate = 0.0, 24000
    notes, on = [], defaultdict(deque)
    for msg in timeline:
        now += msg.time
        if now > 3600:
            raise ValueError("Split long guides into sections")
        if msg.type not in ("note_on", "note_off"):
            continue
        key = msg.channel, msg.note
        i = round(now*rate)
        if msg.type == "note_on" and msg.velocity:
            on[key].append((i,msg.velocity))
        elif on[key]:
            start, velocity = on[key].popleft()
            if i > start:
                notes.append((start, i, msg.note, velocity))
    if not notes:
        raise ValueError("No notes in selected track")
    x = np.zeros(round(now*rate)+1, "f")
    for a,b,n,v in notes:
        t = np.arange(b-a) / rate
        window = np.clip(np.minimum(t/.004, (t[-1]-t)/.012),0,1)
        phase = 2*np.pi*440*2**((n-69)/12)*t
        x[a:b] += window*(np.sin(phase)+.14*np.sin(2*phase))*v/127
    with out.open("xb") as f:
        wavfile.write(f, rate, (x * (23000/max(.001,abs(x).max()))).astype("int16"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["read", "write", "guide"])
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--track", type=int, help="Original MIDI track index, starting at 0")
    a = p.parse_args()
    if a.action == "guide":
        if a.track is None:
            p.error("guide requires --track")
        guide(a.source,a.dest,a.track)
    elif a.action == "write":
        binary = encode(json.loads(a.source.read_text(encoding="utf-8-sig")))
        with a.dest.open("xb") as f:
            f.write(binary)
    else:
        data = read(a.source)
        with a.dest.open("x", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        print("PPQ",data["ppq"],"tempo events",len(data["tempos"]),"warnings",len(data["issues"]))
        for part in data["tracks"]:
            print(part["source_index"],part["name"],len(part["notes"]), "notes")


if __name__ == "__main__":
    main()
