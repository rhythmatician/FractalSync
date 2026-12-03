"""Independently probe joint cardioid endpoint/power and bridge snap."""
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
    source_bytes=(DIR/"post2-cardioid-source.json").read_bytes();source=json.loads(source_bytes)
    score_bytes=(DIR/"choreography-snapshot.json").read_bytes();score=json.loads(score_bytes)
    if hashlib.sha256(score_bytes).hexdigest()!=source["reference_sha256"]:raise ValueError("reference identity mismatch")
    frames=np.asarray(score["frames"],dtype=float);first,finish=source["first_frame"],source["finish_frame"];idx=np.arange(first,finish+1)
    end_angle=.35;power=3.;grid=np.linspace(math.pi-.12,end_angle,10000);points=boundary(grid,np.full_like(grid,1.008));distance=np.r_[0,np.cumsum(abs(np.diff(points)))]
    u=(idx/60.-281.6)/((finish/60.)-281.6);theta=np.interp(u**power*distance[-1],distance,grid);z=boundary(theta,np.asarray(source["radius"]))
    old=frames[finish,0]+1j*frames[finish,1];snap=frames[finish+1,0]+1j*frames[finish+1,1]+.5*(z[-1]-old)
    q=(z.real-.25)**2+z.imag**2;exterior=q*(q+z.real-.25)-z.imag**2/4
    if np.min(exterior)<=0:raise ValueError("probe left the cardioid exterior")
    result={"version":1,"source_sha256":hashlib.sha256(source_bytes).hexdigest(),"reference_sha256":source["reference_sha256"],"power":power,"end_angle":end_angle,"first_frame":first,"finish_frame":finish,"seed":np.column_stack([z.real,z.imag]).tolist(),"snap":[snap.real,snap.imag],"min_exterior_margin":float(np.min(exterior))}
    Path(sys.argv[1]).write_text(json.dumps(result,separators=(",", ":"))+"\n",encoding="utf-8")
    print(f"Post 2 endpoint probe: {len(z)} arc frames, exterior margin {np.min(exterior):.3g}")

if __name__=="__main__":main()
