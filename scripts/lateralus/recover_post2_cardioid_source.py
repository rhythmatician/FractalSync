"""Capture the authored cardioid arc and recorded studio radius/wobble."""
import hashlib
import json
import math
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT=Path(__file__).resolve().parents[2]
DIR=ROOT/"docs/research/lateralus"

def boundary(theta:np.ndarray,radius:np.ndarray)->np.ndarray:
    lam=np.exp(1j*theta);derivative=.5j*(lam-lam*lam);normal=-1j*derivative/np.abs(derivative)
    return lam/2-lam*lam/4+np.minimum(radius-1,.04*theta**2)*normal

def main()->None:
    prior_path,output=map(Path,sys.argv[1:3])
    prior_raw=prior_path.read_bytes();score_raw=(DIR/"choreography-snapshot.json").read_bytes()
    provenance=json.loads((DIR/"choreography-postchorus2-full-c-components.json").read_bytes())
    if hashlib.sha256(prior_raw).hexdigest()!=provenance["historical_snapshot_sha256"]["before_cardioid_run"] or hashlib.sha256(score_raw).hexdigest()!=provenance["reference_sha256"]:
        raise ValueError("studio source or score identity mismatch")
    prior=np.asarray(json.loads(prior_raw)["frames"],dtype=float);score=np.asarray(json.loads(score_raw)["frames"],dtype=float)
    if prior.shape!=(33856,10) or score.shape!=prior.shape:raise ValueError("frame clock mismatch")
    first,finish=16896,17338;i=np.arange(first,finish+1)
    raw=prior[:,1];radius=1.012+.004*np.tanh((raw-gaussian_filter1d(raw,8))/.035)
    grid=np.linspace(math.pi-.12,.18,10000);points=boundary(grid,np.full_like(grid,1.008));distance=np.r_[0,np.cumsum(abs(np.diff(points)))]
    u=(i/60.-281.6)/((finish/60.)-281.6);theta=np.interp(u**2.1*distance[-1],distance,grid);c=boundary(theta,radius[i]);expected=score[i,0]+1j*score[i,1]
    error=float(np.max(abs(c-expected)))
    if error>1e-12:raise ValueError(f"route mismatch {error}")
    result={"version":1,"fps":60,"reference_sha256":hashlib.sha256(score_raw).hexdigest(),"prior_sha256":hashlib.sha256(prior_raw).hexdigest(),"first_frame":first,"finish_frame":finish,"cue_frame":17340,"reference_power":2.1,
            "grid":grid.tolist(),"distance":distance.tolist(),"radius":radius[i].tolist(),"verification":{"max_complex_error":error},
            "scope":"Recorded studio radius/wobble uses a symmetric Gaussian of the pre-route seed; not a causal live input."}
    output.write_text(json.dumps(result,separators=(",", ":"))+"\n",encoding="utf-8")
    print(f"Post 2 cardioid arc: {len(i)} frames, max error {error:.3g}")

if __name__=="__main__":main()
