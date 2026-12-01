"""Replay bridge hold and Swing fixed target/stateful camera without tmp."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def smooth(x):
    u=np.clip(x,0,1)
    return u**3*(10+u*(-15+6*u))


def main():
    artifact_path,score_path=map(Path,sys.argv[1:3])
    d=json.loads(artifact_path.read_bytes())
    score_bytes=score_path.read_bytes()
    if hashlib.sha256(score_bytes).hexdigest()!=d["reference_sha256"]:
        raise ValueError("wrong reference")
    score=json.loads(score_bytes)
    fps=score["fps"]
    if fps!=d["fps"]:
        raise ValueError("frame clock differs")
    a=np.asarray(score["frames"],dtype=float)
    first,start,end=d["bridge_first_frame"],d["swing_first_frame"],d["end_frame_exclusive"]
    bridge_error=float(np.max(abs(a[first:start,2:4])))
    hold_error=float(np.max(abs(a[first:start,9]-d["bridge_rotation"])))
    frames=np.arange(start,end)
    age=frames/fps-372.
    entry=smooth(age/1.1)
    aim=smooth((age-.35)/3.2)
    target=complex(*d["fixed_target"])
    center=target*entry*aim
    center_error=float(np.max(abs(center-(a[frames,2]+1j*a[frames,3]))))
    desired=-1.1*smooth(age/27.)*entry
    gate=d["rotation_gate"]
    zoom=np.asarray(d["gate_zoom"],dtype=float)
    if len(zoom)!=len(frames):
        raise ValueError("gate source has wrong length")
    state=gate["initial_rotation"]
    prev=gate["initial_desired_rotation"]
    prevzoom=gate["initial_zoom"]
    result=[]
    for desired_now,z in zip(desired,zoom):
        if z>=gate["minimum_zoom"] and prevzoom>=gate["minimum_zoom"]:
            state+=np.clip(desired_now-prev,-gate["max_radians_per_frame"],gate["max_radians_per_frame"])*smooth((z-gate["minimum_zoom"])/(gate["full_gain_zoom"]-gate["minimum_zoom"]))
        prev,prevzoom=desired_now,z
        result.append(state)
    rotation_error=float(np.max(abs(np.asarray(result)-a[frames,9])))
    errors={"bridge_center":bridge_error,"bridge_rotation":hold_error,"swing_center":center_error,"swing_rotation":rotation_error}
    if max(errors.values())>1e-12:
        raise ValueError(f"Swing camera mismatch: {errors}")
    print(json.dumps({"frames":end-first,"max_errors":errors}))


if __name__=="__main__":main()
