"""Verify Human fill camera from the captured, minimal source samples."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def main():
    artifact_path,score_path=map(Path,sys.argv[1:3])
    artifact=json.loads(artifact_path.read_bytes())
    score_bytes=score_path.read_bytes()
    if hashlib.sha256(score_bytes).hexdigest()!=artifact["reference_sha256"]:
        raise ValueError("wrong score")
    score=json.loads(score_bytes)
    fps=score["fps"]
    if fps!=artifact["fps"]:
        raise ValueError("frame clock differs")
    first=artifact["fill_first_frame"]
    saved=np.asarray(artifact["fill_camera"],dtype=float)
    frames=np.arange(first,first+len(saved))
    time=frames/fps
    source=np.asarray(artifact["fill_source_camera"],dtype=float)
    source_first=artifact["fill_source_first_frame"]
    shifted=(time-artifact["fill_clock"]["shift_seconds"])*fps
    lo=np.floor(shifted).astype(int)
    frac=(shifted-lo)[:,None]
    before=source[lo-source_first]*(1-frac)+source[lo+1-source_first]*frac
    u=np.clip((time-404.)/1.3,0,1)
    blend=(u**4*(35+u*(-84+u*(70-20*u))))[:,None]
    result=before+(source[frames-source_first]-before)*blend
    release=artifact["tracked_release"]
    anchor=complex(*release["anchor_seed"])
    anchor_center=complex(*release["anchor_center"])
    seed=np.asarray(release["seed"],dtype=float)
    seed=seed[:,0]+1j*seed[:,1]
    old=np.asarray(release["prior_center"],dtype=float)
    old=old[:,0]+1j*old[:,1]
    weight=np.asarray(release["release_weight"])
    root=lambda z:-.5*(1+np.sqrt(-3-4*z))
    tracked=anchor_center+(root(seed)-root(anchor))
    center=tracked+(old-tracked)*weight
    result[:len(seed),0]=center.real
    result[:len(seed),1]=center.imag
    expected=np.asarray(score["frames"])[frames][:,[2,3,4,9]]
    errors=np.max(abs(result-expected),axis=0)
    if np.max(errors)>1e-12:
        raise ValueError(f"captured Human fill differs from score: {errors}")
    print(json.dumps({"frames":len(frames),"max_errors_center_zoom_rotation":errors.tolist()}))


if __name__=="__main__":main()
