"""Recover Chorus 2 camera, tracked handoff, and Guitar Solo 1 hold."""
# Historical recovery oracle; Rust authority: runtime-core/src/point_of_interest.rs.
# Executable parity and its limits: backend/tests/test_lateralus_recovery_parity.py.

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from numpy.typing import NDArray


def fixed_point_minus(seed: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """Historical NumPy oracle; Rust owns point-of-interest evaluation."""
    return .5*(1-np.sqrt(1-4*seed))


def main():
    bands_path, generator_path, score_path, output_path = map(Path,sys.argv[1:5])
    band_bytes, generator_bytes, score_bytes = (p.read_bytes() for p in (bands_path,generator_path,score_path))
    bands=np.loadtxt(bands_path)
    generator,score=map(json.loads,(generator_bytes,score_bytes))
    fps=score["fps"]
    a=np.asarray(score["frames"],dtype=float)
    g=np.asarray(generator["frames"],dtype=float)
    if fps!=60 or generator["fps"]!=fps or a.shape!=g.shape or len(bands)!=len(a):
        raise ValueError("incompatible score or band clocks")
    t=np.arange(len(a))/fps
    def smooth(x):
        u=np.clip(x,0,1)
        return u*u*u*(10+u*(-15+6*u))
    def smooth7(x):
        u=np.clip(x,0,1)
        return u**4*(35+u*(-84+u*(70-20*u)))
    body=pulse=0.
    attacks=[]
    for row in bands:
        body+=(row[0]-body)*.09
        hit=np.clip((row[0]-body-.09)/.62,0,1)
        pulse=max(hit,pulse*.84)
        attacks.append(pulse)
    attacks=np.asarray(attacks)
    start,solo,handoff_start,handoff_end,end=231.02,247.93,246.98,250.08,271.71
    i=np.flatnonzero((t>=start)&(t<handoff_start))
    age=t[i]-start
    bar=9*.705881/2
    entrance=(1+.19*(1-smooth(age/.36)))**smooth(age/.7)
    kick=1+.24*attacks[i]*(1-smooth((age-bar)/.35))
    push=smooth(age/bar)*smooth((solo-t[i])/.85)
    zoom=1.35*entrance*kick*(20/1.35)**push
    seed=a[i,0]+1j*a[i,1]
    eye=fixed_point_minus(seed)
    follow=smooth((age-.55)/1.5)*smooth((solo-t[i])/.95)
    center=eye*follow
    chorus_errors=[float(np.max(abs(zoom-a[i,4]))),float(np.max(abs(center-(a[i,2]+1j*a[i,3]))))]
    j=np.flatnonzero((t>=handoff_start)&(t<handoff_end))
    pullback=smooth7((t[j]-handoff_start)/2.4)
    handoff_zoom=20.*(3.4/20.)**pullback
    c=a[j,0]+1j*a[j,1]
    target=fixed_point_minus(c)
    recenter=smooth7((t[j]-solo+.10)/1.85)
    lift=smooth7((t[j]-solo+.30)/.68)*(1-smooth7((t[j]-solo-.48)/.78))
    handoff_center=(1-recenter)*target+.20j*lift
    handoff_errors=[float(np.max(abs(handoff_zoom-a[j,4]))),float(np.max(abs(handoff_center-(a[j,2]+1j*a[j,3]))))]
    k=np.flatnonzero((t>=handoff_end)&(t<end))
    period=4*3*.705881
    raw=lambda x:.2*np.sin(2*np.pi*x/period)+.46*x
    rotation0=g[k[0],9]
    solo_rotation=rotation0+raw(t[k]-solo)-raw(t[k[0]]-solo)
    solo_errors=[float(np.max(abs(a[k,4]-3.4))),float(np.max(abs(a[k,2:4]))),float(np.max(abs(solo_rotation-a[k,9])))]
    if max(*chorus_errors,*handoff_errors,*solo_errors)>1e-12:
        raise ValueError(f"camera mismatch {chorus_errors} {handoff_errors} {solo_errors}")
    out={"version":1,"fps":fps,"reference_sha256":hashlib.sha256(score_bytes).hexdigest(),
         "bands_sha256":hashlib.sha256(band_bytes).hexdigest(),"generator_sha256":hashlib.sha256(generator_bytes).hexdigest(),
         "chorus":{"first_frame":int(i[0]),"end_frame_exclusive":int(i[-1]+1),"authored_zoom":(1.35*entrance*(20/1.35)**push).tolist(),
                   "kick_attack":attacks[i].tolist(),"kick_multiplier":kick.tolist(),"tracking_weight":follow.tolist(),
                   "center":[[float(x.real),float(x.imag)] for x in center],"rotation":a[i,9].tolist()},
         "handoff":{"first_frame":int(j[0]),"end_frame_exclusive":int(j[-1]+1),"zoom":handoff_zoom.tolist(),
                    "center":[[float(x.real),float(x.imag)] for x in handoff_center],"recenter_weight":recenter.tolist(),
                    "vertical_lift":(.20*lift).tolist(),"rotation":a[j,9].tolist(),
                    "rotation_note":"Final rotation retained as recorded: its pre-override stateful signal has not been independently recovered."},
         "solo":{"first_frame":int(k[0]),"end_frame_exclusive":int(k[-1]+1),"center":[0.,0.],"zoom":3.4,
                 "rotation_start":float(rotation0),"rotation_period":period,"age_origin":solo,"wave_amplitude":.2,"linear_rate":.46},
         "verification":{"chorus_zoom_center":chorus_errors,"handoff_zoom_center":handoff_errors,"solo_zoom_center_rotation":solo_errors},
         "limitations":"Tracked centers use the approved c trajectory; changed c requires re-evaluation. Rotation through the handoff is recorded. Kick attack uses full prior studio-band history."}
    output_path.write_text(json.dumps(out,separators=(",", ":"))+"\n",encoding="utf-8")
    print(json.dumps(out["verification"]))


if __name__=="__main__":
    main()
