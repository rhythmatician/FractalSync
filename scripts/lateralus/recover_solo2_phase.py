"""Recover Solo 2 palette acceleration and its original studio baseline."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def smooth(x):
    u=np.clip(x,0,1)
    return u**3*(10+u*(-15+6*u))


def ease(x):
    u=np.clip(x,0,1)
    return u**4*(35+u*(-84+u*(70-20*u)))


def main():
    bands_path,score_path,output_path=map(Path,sys.argv[1:4])
    bands_bytes,score_bytes=bands_path.read_bytes(),score_path.read_bytes()
    bands=np.loadtxt(bands_path)
    score=json.loads(score_bytes)
    fps=score["fps"]
    a=np.asarray(score["frames"],dtype=float)
    if fps!=60 or len(bands)!=len(a) or bands.shape[1]<3:
        raise ValueError("wrong studio feature clock")
    state=0.
    mid=[]
    for row in bands:
        state+=(row[1]-state)*.018
        mid.append(state)
    mid=np.asarray(mid)
    time=np.arange(len(a))/fps
    ids=np.arange(round(405.3*fps),round(443.*fps)+1)
    t=time[ids]
    before=t<439.
    original=np.empty(len(ids))
    blend=smooth((t[before]-405.3)/.7)
    previous=.69+.07*mid[round(405.3*fps)]+.2*bands[ids[before],2]
    current=.67+.15*mid[ids[before]]
    original[before]=previous+(current-previous)*blend
    blend=smooth((t[~before]-439.)/.7)
    previous=.67+.15*mid[439*fps]
    current=.52+np.clip((t[~before]-439.)/(499.68-439.),0,1)
    original[~before]=previous+(current-previous)*blend
    original+=7.5
    # Preserve the exact original discrete trapezoidal integration and median
    # endpoint-rate estimator from the final accepted revision.
    start,brake,hold,restart,steady=405.3,438.15,439.,440.,443.
    h=round((hold-start)*fps)
    r=round((restart-start)*fps)
    q=round((steady-start)*fps)
    rate=float(np.median(np.diff(original[round((441-start)*fps):q]))*fps)
    phase_end=original[q]+10-rate*(steady-restart)/2
    solo_t=t[:h+1]
    basis=ease((solo_t-start)/(brake-start))*(1-ease((solo_t-brake)/(hold-brake)))
    floor=.003*(1-ease((solo_t-brake)/(hold-brake)))
    def integral(values):
        return np.r_[0,np.cumsum((values[:-1]+values[1:])/(2*fps))]
    amp=(phase_end-original[0]-integral(floor)[-1])/integral(basis)[-1]
    accelerated=original[0]+integral(floor+amp*basis)
    output=original.copy()
    mix=ease((solo_t-start)/1.2)
    output[:h+1]=original[:h+1]+(accelerated-original[:h+1])*mix
    output[h:r+1]=phase_end
    postrate=rate*ease((t[r:q+1]-restart)/(steady-restart))
    output[r:q+1]=phase_end+integral(postrate)
    # At 443 the later finale phase edit starts at zero, preserving this value.
    error=float(np.max(abs(output-a[ids,5])))
    if error>1e-12:
        raise ValueError(f"Solo 2 phase mismatch: {error}")
    out={"version":1,"fps":fps,"reference_sha256":hashlib.sha256(score_bytes).hexdigest(),
         "bands_sha256":hashlib.sha256(bands_bytes).hexdigest(),"first_frame":int(ids[0]),
         "end_frame_exclusive":int(ids[-1]+1),"generator_phase":original.tolist(),"phase":output.tolist(),
         "automation":{"start":start,"brake":brake,"hold":hold,"restart":restart,"steady":steady,
                       "starting_rate":.003,"amplitude":float(amp),"end_phase":float(phase_end),
                       "restart_rate":rate,"endpoint_extra_cycles":10.,"integration":"trapezoidal_60hz"},
         "max_phase_error":error,
         "limitations":"Baseline depends on the pinned studio mid/high features; the target uses the future 443 s reference phase and estimated rate. This is studio choreography, not a causal live strategy. Page palette overlays are separate."}
    output_path.write_text(json.dumps(out,separators=(",", ":"))+"\n",encoding="utf-8")
    print(json.dumps({"frames":len(ids),"max_error":error,"amplitude":float(amp),"restart_rate":rate}))


if __name__=="__main__":main()
