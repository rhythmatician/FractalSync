"""Capture the original seed/radius for the Post 2 cardioid approach."""
import hashlib
import json
import math
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT=Path(__file__).resolve().parents[2]
DIR=ROOT/"docs/research/lateralus"

def boundary(theta:float,radius:np.ndarray)->np.ndarray:
    lam=np.exp(1j*theta);derivative=.5j*(lam-lam*lam);normal=-1j*derivative/abs(derivative)
    return lam/2-lam*lam/4+np.minimum(radius-1,.04*theta**2)*normal

def smooth(x:np.ndarray)->np.ndarray:
    x=np.clip(x,0,1);return x*x*x*(10+x*(-15+6*x))

def main()->None:
    prior_path,output=map(Path,sys.argv[1:3]);prior_raw=prior_path.read_bytes();score_raw=(DIR/"choreography-snapshot.json").read_bytes()
    provenance=json.loads((DIR/"choreography-postchorus2-full-c-components.json").read_bytes())
    if hashlib.sha256(prior_raw).hexdigest()!=provenance["historical_snapshot_sha256"]["before_cardioid_run"] or hashlib.sha256(score_raw).hexdigest()!=provenance["reference_sha256"]:raise ValueError("studio source or score identity mismatch")
    prior=np.asarray(json.loads(prior_raw)["frames"],dtype=float);score=np.asarray(json.loads(score_raw)["frames"],dtype=float)
    if prior.shape!=(33856,10) or score.shape!=prior.shape:raise ValueError("frame clock mismatch")
    first,end=16680,16896;i=np.arange(first,end);raw=prior[:,1];radius=1.012+.004*np.tanh((raw-gaussian_filter1d(raw,8))/.035)
    old=prior[i,0]+1j*prior[i,1];target=boundary(math.pi-.12,radius[i]);w=smooth((i/60.-280.)/1.6);z=old+(target-old)*w;expected=score[i,0]+1j*score[i,1];error=float(np.max(abs(z-expected)))
    if error>1e-12:raise ValueError(f"join mismatch {error}")
    result={"version":1,"fps":60,"reference_sha256":hashlib.sha256(score_raw).hexdigest(),"prior_sha256":hashlib.sha256(prior_raw).hexdigest(),"first_frame":first,"end_frame_exclusive":end,"reference_start":280.,"join_seconds":281.6,
            "prior":np.column_stack([old.real,old.imag]).tolist(),"radius":radius[i].tolist(),"verification":{"max_complex_error":error},
            "scope":"Recorded studio seed and noncausal Gaussian wobble; join may be inside cardioid before the exterior arc."}
    output.write_text(json.dumps(result,separators=(",", ":"))+"\n",encoding="utf-8");print(f"Post 2 join: {len(i)} frames, max error {error:.3g}")

if __name__=="__main__":main()
