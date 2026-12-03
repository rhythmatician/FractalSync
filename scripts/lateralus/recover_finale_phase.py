"""Recover finale phase's original baseline and later full-cycle sweep."""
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
    band_bytes,score_bytes=bands_path.read_bytes(),score_path.read_bytes()
    bands=np.loadtxt(bands_path)
    score=json.loads(score_bytes)
    fps=score["fps"]
    a=np.asarray(score["frames"],dtype=float)
    if fps!=60 or len(bands)!=len(a) or bands.shape[1]<3:
        raise ValueError("wrong studio feature clock")
    # Keep the one-cycle offset after the sweep through the next cue.
    i=np.arange(443*fps,round(517.05*fps))
    t=i/fps
    # Original generator switches from the finale phase ramp to the Spiral
    # out source; its transition uses shortest wrapped phase displacement.
    original=.52+np.clip((t-439.)/(499.68-439.),0,1)
    mask=t>=499.68
    previous=.52+(499.68-1e-7-439.)/(499.68-439.)
    current=.58+.025*bands[i[mask],1]
    delta=current-previous
    delta-=np.round(delta)
    blend=smooth((t[mask]-499.68)/1.1)
    original[mask]=np.where(blend<1.,previous+delta*blend,current)
    original+=17.5
    sweep_count=517*fps-443*fps+1
    sweep_time=t[:sweep_count]
    rate=ease((sweep_time-443.)/2.)*(1-ease((sweep_time-(517.-3.))/3.))
    area=np.r_[0,np.cumsum((rate[:-1]+rate[1:])/(2*fps))]
    sweep=np.r_[area/area[-1],np.ones(len(i)-sweep_count)]
    phase=original+sweep
    error=float(np.max(abs(phase-a[i,5])))
    if error>1e-12:
        raise ValueError(f"finale phase mismatch: {error}")
    out={"version":1,"fps":fps,"reference_sha256":hashlib.sha256(score_bytes).hexdigest(),
         "bands_sha256":hashlib.sha256(band_bytes).hexdigest(),"first_frame":int(i[0]),
         "end_frame_exclusive":int(i[-1]+1),"generator_phase":original.tolist(),
         "sweep":sweep.tolist(),"phase":phase.tolist(),"max_phase_error":error,
         "automation":{"start":443.,"end":517.,"cycles":1.,"attack":2.,"release":3.,
                       "shape":"septic_rate_integrated_trapezoidal_60hz"},
         "limitations":"Stored score phase; page palette and offline render are separate. Sweep normalization uses the full fixed 443–517 interval, not a causal estimator. The Spiral out source is current studio mid RMS, not its smoothed version."}
    output_path.write_text(json.dumps(out,separators=(",", ":"))+"\n",encoding="utf-8")
    print(json.dumps({"frames":len(i),"max_phase_error":error}))


if __name__=="__main__":main()
