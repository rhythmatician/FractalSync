"""Verify Human hold seed, tracked center and lens from captured inputs."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import BPoly


def main():
    artifact_path,score_path=map(Path,sys.argv[1:3])
    artifact=json.loads(artifact_path.read_bytes())
    score_bytes=score_path.read_bytes()
    if hashlib.sha256(score_bytes).hexdigest()!=artifact["reference_sha256"]:
        raise ValueError("wrong reference score")
    score=json.loads(score_bytes)
    fps=score["fps"]
    if fps!=artifact["fps"]:
        raise ValueError("wrong frame clock")
    info=artifact["seed_curve"]
    samples=np.asarray(info["end_fit_seed_samples"],dtype=float)
    values=samples[:,0]+1j*samples[:,1]
    clock=np.asarray(info["end_fit_frame_offsets"],dtype=float)/fps
    coef=np.polynomial.polynomial.polyfit(clock,values,info["end_fit_degree"])
    start=complex(*info["start_position"])
    curve=BPoly.from_derivatives([info["hold_until"],info["end"]],
          [[start,0j,0j],[values[-1],coef[1],2*coef[2]]])
    old=np.asarray(artifact["reference_seed_center"],dtype=float)
    frames=np.arange(artifact["first_frame"],artifact["first_frame"]+len(old))
    time=frames/fps
    result=np.full(len(old),start,dtype=complex)
    mask=time>=info["hold_until"]
    result[mask]=curve(time[mask])
    old_seed=old[:,0]+1j*old[:,1]
    root=lambda c:-.5*(1+np.sqrt(-3-4*c))
    center=old[:,2]+1j*old[:,3]+(root(result)-root(old_seed))
    expected=np.asarray(score["frames"])[frames]
    errors={"seed":float(np.max(abs(result-(expected[:,0]+1j*expected[:,1])))),
            "center":float(np.max(abs(center-(expected[:,2]+1j*expected[:,3])))),
            "zoom":float(np.max(abs(expected[:,4]-artifact["zoom"]))),
            "rotation":float(np.max(abs(expected[:,9]-artifact["rotation"])))}
    if max(errors.values())>1e-12:
        raise ValueError(f"Human hold reconstruction differs from score: {errors}")
    print(json.dumps({"frames":len(frames),"max_errors":errors}))


if __name__=="__main__":main()
