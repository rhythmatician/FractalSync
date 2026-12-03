"""Recover stored pinch and outro phase, including the original cue blend."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def smooth(x):
    u=np.clip(x,0,1)
    return u**3*(10+u*(-15+6*u))


def main():
    bands_path,score_path,output_path=map(Path,sys.argv[1:4])
    band_bytes,score_bytes=bands_path.read_bytes(),score_path.read_bytes()
    bands=np.loadtxt(bands_path)
    score=json.loads(score_bytes)
    fps=score["fps"]
    a=np.asarray(score["frames"],dtype=float)
    if fps!=60 or len(bands)!=len(a) or bands.shape[1]<3:
        raise ValueError("wrong studio feature clock")
    i=np.flatnonzero(np.arange(len(a))/fps>=517.05)
    t=i/fps
    mid,low=bands[i,1],bands[i,0]
    pinch=t<531.
    generator=np.empty(len(i))
    age=t[pinch]-517.05
    blend=smooth(age/.7)
    previous=.58+.025*mid[pinch]
    target=.58+.15*mid[pinch]*smooth(age/2.)
    generator[pinch]=previous+(target-previous)*blend
    blend=smooth((t[~pinch]-531.)/.7)
    previous=.58+.15*mid[~pinch]
    target=.03+.18*low[~pinch]+.36*mid[~pinch]
    generator[~pinch]=previous+(target-previous)*blend
    phase=generator+18.5
    error=float(np.max(abs(phase-a[i,5])))
    if error>1e-12:
        raise ValueError(f"pinch/outro phase mismatch: {error}")
    out={"version":1,"fps":fps,"reference_sha256":hashlib.sha256(score_bytes).hexdigest(),
         "bands_sha256":hashlib.sha256(band_bytes).hexdigest(),"first_frame":int(i[0]),
         "end_frame_exclusive":int(i[-1]+1),"generator_phase":generator.tolist(),"carried_cycles":18.5,
         "phase":phase.tolist(),"max_phase_error":error,
         "limitations":"Uses pinned studio low/mid RMS. Stored score phase is distinct from page effects, video echo and offline-render composition."}
    output_path.write_text(json.dumps(out,separators=(",", ":"))+"\n",encoding="utf-8")
    print(json.dumps({"frames":len(i),"max_phase_error":error}))


if __name__=="__main__":main()
