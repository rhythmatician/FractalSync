"""Independent joint join/arc/radius probe against captured studio inputs."""
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
DIR=ROOT/"docs/research/lateralus"

def boundary(theta:np.ndarray,radius:np.ndarray)->np.ndarray:
    lam=np.exp(1j*theta);d=.5j*(lam-lam*lam);normal=-1j*d/np.abs(d)
    return lam/2-lam*lam/4+np.minimum(radius-1,.04*theta**2)*normal

def main()->None:
    join_bytes=(DIR/"post2-join-source.json").read_bytes();arc_bytes=(DIR/"post2-cardioid-source.json").read_bytes();score_bytes=(DIR/"choreography-snapshot.json").read_bytes()
    join=json.loads(join_bytes);arc=json.loads(arc_bytes);score=json.loads(score_bytes)
    if hashlib.sha256(score_bytes).hexdigest()!=join["reference_sha256"] or join["reference_sha256"]!=arc["reference_sha256"] or join["prior_sha256"]!=arc["prior_sha256"]:raise ValueError("source identity mismatch")
    base,gain,start,power,end_angle=1.014,.006,279.,3.,.35
    radius=lambda r:base+gain*(np.asarray(r)-1.012)/.004
    j=np.arange(join["first_frame"],join["end_frame_exclusive"]);p=np.asarray(join["prior"]);old=p[:,0]+1j*p[:,1];target=boundary(np.full(len(j),math.pi-.12),radius(join["radius"]));u=np.clip((j/60-start)/(281.6-start),0,1);weight=u**3*(10+u*(-15+6*u));join_seed=old+(target-old)*weight
    i=np.arange(arc["first_frame"],arc["finish_frame"]+1);grid=np.linspace(math.pi-.12,end_angle,10000);points=boundary(grid,np.full_like(grid,1.008));distance=np.r_[0,np.cumsum(abs(np.diff(points)))];u=(i/60.-281.6)/((arc["finish_frame"]/60.)-281.6);theta=np.interp(u**power*distance[-1],distance,grid);arc_seed=boundary(theta,radius(arc["radius"]))
    frames=np.asarray(score["frames"],dtype=float);last=arc["finish_frame"];old_end=frames[last,0]+1j*frames[last,1];snap=frames[last+1,0]+1j*frames[last+1,1]+.5*(arc_seed[-1]-old_end);q=(arc_seed.real-.25)**2+arc_seed.imag**2;margin=q*(q+arc_seed.real-.25)-arc_seed.imag**2/4
    if np.min(margin)<=0:raise ValueError("radius probe left cardioid exterior")
    result={"version":1,"join_source_sha256":hashlib.sha256(join_bytes).hexdigest(),"arc_source_sha256":hashlib.sha256(arc_bytes).hexdigest(),"reference_sha256":arc["reference_sha256"],"base":base,"noise_gain":gain,"join_start":start,"power":power,"end_angle":end_angle,
            "join_seed":np.column_stack([join_seed.real,join_seed.imag]).tolist(),"arc_seed":np.column_stack([arc_seed.real,arc_seed.imag]).tolist(),"snap":[snap.real,snap.imag],"min_exterior_margin":float(np.min(margin))}
    Path(sys.argv[1]).write_text(json.dumps(result,separators=(",", ":"))+"\n",encoding="utf-8");print(f"Post 2 radius probe: {len(j)} join + {len(i)} arc frames; exterior margin {np.min(margin):.3g}")

if __name__=="__main__":main()
