"""Offline end-to-end check using synthetic material only."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import numpy as np
from scipy.io import wavfile
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import draft
import score
import finish
import picture
import otomad


def check(d):
    sr=48000
    t=np.arange(sr*2)/sr
    audio=.22*np.sin(2*np.pi*440*t)
    tone=np.repeat(audio[:sr,None],2,axis=1).astype("f")
    single=otomad.fit(tone[:,:1],sr//2,.012)
    assert single.shape==(sr//2,1) and np.isfinite(single).all()
    noise=np.random.default_rng(7).normal(0,.1,(sr*3,2)).astype("f")
    noise[93000:117000]=-.4*noise[12000:36000]
    wavfile.write(d/"splice.wav",sr,noise)
    found=otomad.match_repeat(d/"splice.wav",.25,.5,1,2.8)
    assert abs(found["match_s"]-93000/sr)<.0002 and found["correlation"]<-.99
    altered=otomad.warp(tone,sr,.015,[(19200,14400),(28800,31200)],"tone",[])
    for start,end in [(0,14400),(14400,31200),(31200,48000)]:
        chunk=altered[start+1200:end-1200,0]
        peak=np.argmax(abs(np.fft.rfft(chunk*np.hanning(len(chunk)),sr)))
        assert abs(peak-440)<=3
    audio[sr:]=.2*np.sin(2*np.pi*523.25*t[sr:])
    wavfile.write(d/"tone.wav",sr,audio.astype("f"))
    rough=draft.transcribe(d/"tone.wav",120,beats=4)
    assert [row[2] for row in rough["tracks"][0]["notes"]]==[69,72]
    rough["tempos"].append([2,150])
    (d/"lead.mid").write_bytes(score.encode(rough))
    parsed=score.read(d/"lead.mid")
    assert parsed["tracks"][0]["notes"][1][:3]==[2,2,72]
    assert not parsed["issues"]
    score.guide(d/"lead.mid",d/"guide.wav",1)
    rate,signal=wavfile.read(d/"guide.wav")
    assert abs(len(signal)/rate-1.8)<.001
    plan=dict(music="tone.wav",anchors=[[0,0],[2,1],[4,1.8]],intro_s=.1,music_db=-5,
              cuts={"a":["tone.wav",.1,.51],"b":["tone.wav",1.1,1.24]},
              events=[dict(cut="a",part="sing",beat=0,beats=1,early_ms=20,notes=[[0,69],[.5,72]],
                           warp=[[.17,.25],[.28,.6]]),
                      dict(cut="b",part="perc",beat=2.5,beats=.5,pan=.5)])
    f=d/"plan.json"
    f.write_text(json.dumps(plan),encoding="utf-8")
    folder=d/"stems"
    otomad.arrange(f,d/"listen",True)
    otomad.arrange(f,folder,False)
    cues=json.loads((folder/"cues.json").read_text(encoding="utf-8"))
    assert abs(cues["cues"][1]["hit_s"]-1.3)<1e-6
    assert cues["cues"][0]["start_s"]==.08
    assert cues["cues"][0]["warp_s"]==[[.17,.225],[.28,.4]]
    for points in ([(100,200)], [(7000,9000),(8000,6000)]):
        try:
            otomad.warp(np.zeros((18000,2),"f"),18000,0,points,"bad",[])
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid warp accepted")
    finish.mix(f,folder,d/"print",0,0,False)
    master=d/"print/master.wav"
    assert len(otomad.read(master))==round(sr*2.1)
    Image.new("RGB",(320,180),"teal").save(d/"a.png")
    Image.new("RGB",(320,180),"gold").save(d/"b.png")
    (d/"art.json").write_text(json.dumps({"background":"a.png","images":{"b":"b.png"}}))
    picture.render(folder/"cues.json",d/"art.json",d/"clip.mp4",320,30)
    finish.mux(d/"clip.mp4",master,d/"movie.mp4")
    frames,_=otomad.run("-i",d/"movie.mp4","-an","-pix_fmt","rgb24","-f","rawvideo","-")
    assert len(frames)==63*320*180*3
    assert abs(len(otomad.read(d/"movie.mp4"))/sr-2.1)<1/30
    plan["exclude"]=[["tone.wav",.49,.62]]
    f.write_text(json.dumps(plan))
    try:
        otomad.arrange(f,d/"rejected",True)
    except ValueError as e:
        assert "Excluded" in str(e)
    else:
        raise AssertionError("Forbidden overlapping cut was accepted")


if __name__=="__main__":
    with TemporaryDirectory() as directory:
        check(Path(directory))
    print("OK")
