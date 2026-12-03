"""Recover the bridge phase's future-anchored studio freeze and transition."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def smooth(x):
    u=np.clip(x,0,1)
    return u**3*(10+u*(-15+6*u))


def ease(x):
    u=np.clip(x,0,1)
    return u**4*(35+u*(-84+u*(70-20*u)))


def main():
    bands_path,score_path,output_path=map(Path,sys.argv[1:4])
    band_bytes,score_bytes=bands_path.read_bytes(),score_path.read_bytes()
    bands=np.loadtxt(bands_path)
    score=json.loads(score_bytes)
    fps=score["fps"]
    frames=np.asarray(score["frames"],dtype=float)
    if fps!=60 or len(bands)!=len(frames) or bands.shape[1]<3:
        raise ValueError("incompatible studio score and features")
    mid=0.
    history=[]
    for x in bands[:,1]:
        mid+=(x-mid)*.018
        history.append(mid)
    history=np.asarray(history)
    first,end=289*fps,372*fps
    i=np.arange(first,end)
    t=i/fps
    cues=np.array([289.,297.,305.,322.,20327/60.,372.])
    section=np.searchsorted(cues,t,side="right")-1
    cue_frames=np.floor(cues[section]*fps+.5).astype(int)
    old_postchorus=(.05+.18*(289.-1e-7-271.71)+.30*history[first])%1.
    previous=np.where(section==0,old_postchorus,.09+.05*history[cue_frames])
    mix=smooth((t-cues[section])/np.where(section==0,.05,.7))
    generator=previous+((.09+.05*history[i])-previous)*mix
    original=generator+7.5
    anchor=7.5+.09+.05*history[300*fps]
    freeze=ease((t-289.)/.55)
    late=.55*ease((t-370.5)/(399.-370.5))
    result=original+(anchor-original)*freeze+late
    error=float(np.max(abs(result-frames[i,5])))
    if error>1e-12:
        raise ValueError(f"bridge phase differs from approved: {error}")
    out={"version":1,"fps":fps,"reference_sha256":hashlib.sha256(score_bytes).hexdigest(),
         "bands_sha256":hashlib.sha256(band_bytes).hexdigest(),"first_frame":first,"end_frame_exclusive":end,
         "generator_phase":generator.tolist(),"carried_chorus_cycles":7.5,"anchor_phase":float(anchor),
         "anchor_source":{"mid_smoothing":.018,"mid_gain":.05,"bridge_base":.09,"sample_seconds":300.,"smoothed_mid":float(history[300*fps])},
         "freeze_weight":freeze.tolist(),"late_ramp":late.tolist(),"phase":result.tolist(),"max_phase_error":error,
         "limitations":"The studio freeze uses the t=300 anchor beginning at t=289, so it is noncausal before 300 s. Page/shader palette composition and perceived color are separate."}
    output_path.write_text(json.dumps(out,separators=(",", ":"))+"\n",encoding="utf-8")
    print(json.dumps({"frames":len(i),"max_phase_error":error,"future_anchor_until_seconds":300.}))


if __name__=="__main__":main()
