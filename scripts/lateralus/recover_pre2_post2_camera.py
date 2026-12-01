"""Recover pre-chorus 2 guitar/kick zoom and post-chorus 2 camera."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def smooth(x):
    x=np.clip(x,0,1)
    return x*x*x*(10+x*(-15+6*x))


def main():
    bands_path,generator_path,score_path,output_path=map(Path,sys.argv[1:5])
    raw=[p.read_bytes() for p in (bands_path,generator_path,score_path)]
    bands=np.loadtxt(bands_path)
    generator,score=map(json.loads,raw[1:])
    fps=score["fps"]
    frames=np.asarray(score["frames"],dtype=float)
    original=np.asarray(generator["frames"],dtype=float)
    if fps!=60 or generator["fps"]!=fps or len(bands)!=len(frames) or bands.shape[1]!=5 or original.shape!=frames.shape:
        raise ValueError("expected matching score and five-column studio features")
    time=np.arange(len(frames))/fps
    guitar_body=guitar_follow=low_body=kick=0.
    guitar=[]
    attacks=[]
    for row in bands:
        low_body+=(row[0]-low_body)*.09
        attack=np.clip((row[0]-low_body-.09)/.62,0,1)
        kick=max(attack,kick*.84)
        attacks.append(kick)
        guitar_body+=(row[4]-guitar_body)*.065
        accent=np.clip((row[4]-guitar_body)*1.8,0,1)
        level=np.clip(.62*row[4]+.52*accent,0,1)
        guitar_follow+=(level-guitar_follow)*.44
        guitar.append(guitar_follow)
    guitar=np.asarray(guitar)
    attacks=np.asarray(attacks)
    first,last=203.55,231.02
    i=np.flatnonzero((time>=first)&(time<last))
    fade=smooth((time[i]-first)/.45)*smooth((last-time[i])/.45)
    guitar_multiplier=1+.21*guitar[i]*fade
    bar=9*.705881/2
    lead=smooth((time[i]-last+1.9)/.36)
    release=1-smooth((time[i]-last-bar)/.35)
    kick_multiplier=1+.24*attacks[i]*lead*release
    zoom=1.35*guitar_multiplier*kick_multiplier
    pre_errors=[float(np.max(abs(zoom-frames[i,4]))),float(np.max(abs(frames[i,2:4]))),float(np.max(abs(frames[i,9])))]
    j=np.flatnonzero((time>=271.71)&(time<289.))
    blend=smooth((time[j]-271.71)/.7)
    post_zoom=3.4*(1.35/3.4)**blend
    post_errors=[float(np.max(abs(post_zoom-frames[j,4]))),float(np.max(abs(frames[j,2:4]))),float(np.max(abs(original[j,9]-frames[j,9])))]
    if max(*pre_errors,*post_errors)>1e-12:
        raise ValueError(f"camera replay mismatch: {pre_errors} {post_errors}")
    out={"version":1,"fps":fps,"reference_sha256":hashlib.sha256(raw[2]).hexdigest(),
         "bands_sha256":hashlib.sha256(raw[0]).hexdigest(),"generator_sha256":hashlib.sha256(raw[1]).hexdigest(),
         "prechorus2":{"first_frame":int(i[0]),"end_frame_exclusive":int(i[-1]+1),"center":[0.,0.],"rotation":0.,"authored_zoom":1.35,
            "guitar_follow":guitar[i].tolist(),"guitar_gain":(.21*fade).tolist(),"guitar_multiplier":guitar_multiplier.tolist(),
            "kick_attack":attacks[i].tolist(),"kick_gain":(.24*lead*release).tolist(),"kick_multiplier":kick_multiplier.tolist(),"final_zoom":zoom.tolist(),
            "source":"pinned studio guitar stem envelope and mixed low-band attack; causal filters carry earlier history"},
         "postchorus2":{"first_frame":int(j[0]),"end_frame_exclusive":int(j[-1]+1),"center":[0.,0.],"zoom":post_zoom.tolist(),
            "zoom_transition":{"from":3.4,"to":1.35,"start":271.71,"duration":.7,"shape":"cubic_smoothstep_geometric"},
            "rotation":original[j,9].tolist(),"rotation_source":"generator state; zoom-dependent rotation gate holds angle once below threshold",
            "audio_drive":"no direct audio contribution to these camera channels; c and visual effects are separate"},
         "verification":{"pre2_zoom_center_rotation":pre_errors,"post2_zoom_center_rotation":post_errors}}
    output_path.write_text(json.dumps(out,separators=(",", ":"))+"\n",encoding="utf-8")
    print(json.dumps(out["verification"]))


if __name__=="__main__":
    main()
