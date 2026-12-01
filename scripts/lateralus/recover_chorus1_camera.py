"""Recover original mini-Julia camera approach, compensation and time warp."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def main():
    before_path, shallow_path, moving_path, bands_path, score_path, output_path = map(Path,sys.argv[1:7])
    raw = [p.read_bytes() for p in (before_path,shallow_path,moving_path,bands_path,score_path)]
    before, shallow, moving, score = (json.loads(raw[i]) for i in (0,1,2,4))
    fps = score["fps"]
    if fps != 60 or any(x["fps"] != fps for x in (before,shallow,moving)):
        raise ValueError("unexpected score clock")
    base, intro, moving, approved = (np.asarray(x["frames"],dtype=float) for x in (before,shallow,moving,score))
    bands = np.loadtxt(bands_path)
    if any(x.shape != approved.shape for x in (base,intro,moving)) or len(bands)!=len(base):
        raise ValueError("incompatible score or band lengths")
    t=np.arange(len(base))/fps
    def ease(x):
        u=np.clip(x,0,1)
        return u**4*(35+u*(-84+u*(70-20*u)))
    first=math_ceil(152.66*fps)
    approach=np.flatnonzero((t>=152.66)&(t<155.84))
    candidate=complex(-.6942364732799464,.3690863564258329)
    coefficient=1+0j
    orbit=candidate
    for _ in range(10):
        coefficient*=2*orbit
        orbit=orbit*orbit+candidate
    turn=(np.angle(coefficient)+np.pi/2)%np.pi-np.pi/2
    land=152.66+9*.705881/2
    dive=ease((t[approach]-152.66-.60)/(land-152.66-.60))*(1-ease((t[approach]-168.97+2.55)/2.45))
    approach_zoom=np.exp((1-dive)*np.log(base[approach,4])+dive*np.log(32.))
    approach_rotation=(1-dive)*base[approach,9]+dive*turn
    approach_errors=[float(np.max(np.abs(approach_zoom-intro[approach,4]))),float(np.max(np.abs(approach_rotation-intro[approach,9]))),float(np.max(np.abs(base[approach,2:4]-intro[approach,2:4])))]
    body=pulse=0.
    attack=[]
    for row in bands:
        body+=.09*(row[0]-body)
        hit=np.clip((row[0]-body-.09)/.62,0,1)
        pulse=max(hit,.84*pulse)
        attack.append(pulse)
    attack=np.asarray(attack)
    settled=np.flatnonzero((t>=155.84)&(t<167.0))
    w=ease((t[settled]-155.84)/.8)*(1-ease((t[settled]-166.2)/.8))
    c=moving[settled,0]+1j*moving[settled,1]
    coeff=np.ones(len(settled),complex)
    orbit=c.copy()
    for _ in range(10):
        coeff*=2*orbit
        orbit=orbit*orbit+c
    scale_factor=np.exp(w*np.log(np.clip(abs(coeff)/abs(coefficient),.9,1.1)))
    kick_factor=1+.045*attack[settled]*w
    turn_offset=w*np.clip(np.angle(coeff/coefficient),-.12,.12)
    expected_zoom=intro[settled,4]*scale_factor*kick_factor
    expected_rotation=intro[settled,9]+turn_offset
    settled_errors=[float(np.max(np.abs(expected_zoom-moving[settled,4]))),float(np.max(np.abs(expected_rotation-moving[settled,9])))]
    tail=np.flatnonzero((t>=166.2)&(t<170.8))
    clock=(t[tail]-ease((t[tail]-166.2)/(170.8-166.2)))*fps
    lo=np.floor(clock).astype(int)
    frac=(clock-lo)[:,None]
    replay=moving[lo]*(1-frac)+moving[lo+1]*frac
    camera=[2,3,4,9]
    tail_error=float(np.max(np.abs(replay[:,camera]-approved[tail][:,camera])))
    before_tail=np.flatnonzero((t>=152.66)&(t<166.2))
    direct_error=float(np.max(np.abs(moving[before_tail][:,camera]-approved[before_tail][:,camera])))
    if max(*approach_errors,*settled_errors,tail_error,direct_error)>1e-12:
        raise ValueError(f"camera replay mismatch: {approach_errors}, {settled_errors}, {tail_error}, {direct_error}")
    out={"version":1,"reference_sha256":hashlib.sha256(raw[4]).hexdigest(),
         "input_sha256":{name:hashlib.sha256(value).hexdigest() for name,value in zip(["before","shallow","moving","bands"],raw[:4])},
         "fps":fps,"first_frame":first,"end_frame_exclusive":math_ceil(170.8*fps),
         "camera":[[float(r[k]) for k in camera] for r in approved[first:math_ceil(170.8*fps)]],
         "approach":{"start":152.66,"land":land,"depth":32.,"target_rotation":float(turn),"center":"prior camera center","interpolation":"septic log-zoom and linear-angle blend",
                     "first_frame":int(approach[0]),"prior_camera":base[approach][:,camera].tolist()},
         "settled":{"first_frame":int(settled[0]),"reference_c":[candidate.real,candidate.imag],"orbit_derivative_steps":10,
                    "seed":moving[settled,:2].tolist(),"baseline_zoom":intro[settled,4].tolist(),"tracking_scale_factor":scale_factor.tolist(),
                    "kick_attack":attack[settled].tolist(),"kick_multiplier":kick_factor.tolist(),
                    "baseline_rotation":intro[settled,9].tolist(),"tracking_rotation_offset":turn_offset.tolist()},
         "tail_clock":{"start":166.2,"end":170.8,"delay_seconds":1.,"shape":"septic_smoothstep","interpolation":"linear full camera samples",
                       "source_first_frame":int(lo.min()),"source_camera":moving[lo.min():lo.max()+2][:,camera].tolist()},
         "verification":{"approach_errors_zoom_rotation_center":approach_errors,"settled_errors_zoom_rotation":settled_errors,"tail_camera_error":tail_error,"direct_camera_error":direct_error},
         "limitations":"Settled compensation is computed from the pre-retiming seed. The final tail interpolates complete camera frames; do not independently retime multiplicative factors. Center is inherited, not a tracked mini-Julia landmark."}
    output_path.write_text(json.dumps(out,separators=(",", ":"))+"\n",encoding="utf-8")
    print(json.dumps(out["verification"]))


def math_ceil(value):
    return int(np.ceil(value-1e-9))


if __name__ == "__main__":
    main()
