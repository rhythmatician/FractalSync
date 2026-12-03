"""Replay Chorus 1's captured camera operations without temporary scores."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def ease(x):
    u=np.clip(x,0,1)
    return u**4*(35+u*(-84+u*(70-20*u)))


def main():
    artifact_path,score_path=map(Path,sys.argv[1:3])
    d=json.loads(artifact_path.read_bytes())
    score_bytes=score_path.read_bytes()
    if hashlib.sha256(score_bytes).hexdigest()!=d["reference_sha256"]:
        raise ValueError("wrong reference score")
    score=json.loads(score_bytes)
    fps=score["fps"]
    if fps!=d["fps"]:
        raise ValueError("frame clock differs")
    expected=np.asarray(score["frames"],dtype=float)
    a=d["approach"]
    prior=np.asarray(a["prior_camera"],dtype=float)
    frames=np.arange(a["first_frame"],a["first_frame"]+len(prior))
    t=frames/fps
    dive=ease((t-a["start"]-.60)/(a["land"]-a["start"]-.60))*(1-ease((t-168.97+2.55)/2.45))
    result=prior.copy()
    result[:,2]=np.exp((1-dive)*np.log(prior[:,2])+dive*np.log(a["depth"]))
    result[:,3]=(1-dive)*prior[:,3]+dive*a["target_rotation"]
    errors={"approach":float(np.max(abs(result-expected[frames][:,[2,3,4,9]])))}
    s=d["settled"]
    seeds=np.asarray(s["seed"],dtype=float)
    seeds=seeds[:,0]+1j*seeds[:,1]
    frames=np.arange(s["first_frame"],s["first_frame"]+len(seeds))
    t=frames/fps
    c0=complex(*s["reference_c"])
    ref=1+0j
    q=c0
    coefficient=np.ones(len(seeds),complex)
    orbit=seeds.copy()
    for _ in range(s["orbit_derivative_steps"]):
        ref*=2*q
        q=q*q+c0
        coefficient*=2*orbit
        orbit=orbit*orbit+seeds
    w=ease((t-155.84)/.8)*(1-ease((t-166.2)/.8))
    scale=np.exp(w*np.log(np.clip(abs(coefficient)/abs(ref),.9,1.1)))
    kick=1+.045*np.asarray(s["kick_attack"])*w
    turn=w*np.clip(np.angle(coefficient/ref),-.12,.12)
    errors["scale_factor"]=float(np.max(abs(scale-np.asarray(s["tracking_scale_factor"]))))
    errors["kick_multiplier"]=float(np.max(abs(kick-np.asarray(s["kick_multiplier"]))))
    errors["turn_offset"]=float(np.max(abs(turn-np.asarray(s["tracking_rotation_offset"]))))
    pre=t<166.2
    zoom=np.asarray(s["baseline_zoom"])*scale*kick
    rotation=np.asarray(s["baseline_rotation"])+turn
    errors["settled_zoom"]=float(np.max(abs(zoom[pre]-expected[frames[pre],4])))
    errors["settled_rotation"]=float(np.max(abs(rotation[pre]-expected[frames[pre],9])))
    tail=d["tail_clock"]
    frames=np.flatnonzero((np.arange(len(expected))/fps>=tail["start"])&(np.arange(len(expected))/fps<tail["end"]))
    t=frames/fps
    clock=(t-ease((t-tail["start"])/(tail["end"]-tail["start"])))*fps
    lo=np.floor(clock).astype(int)
    fraction=(clock-lo)[:,None]
    source=np.asarray(tail["source_camera"],dtype=float)
    local=lo-tail["source_first_frame"]
    camera=source[local]*(1-fraction)+source[local+1]*fraction
    errors["tail"]=float(np.max(abs(camera-expected[frames][:,[2,3,4,9]])))
    if max(errors.values())>1e-12:
        raise ValueError(f"Chorus 1 camera mismatch: {errors}")
    print(json.dumps(errors))


if __name__=="__main__":main()
