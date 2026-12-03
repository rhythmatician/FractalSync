"""Recover stored Human phase slowdown and saturation; no page overlay."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def ease(x):
    u=np.clip(x,0,1)
    return u**4*(35+u*(-84+u*(70-20*u)))


def main():
    swing_path,bands_path,score_path,output_path=map(Path,sys.argv[1:5])
    swing_bytes,bands_bytes,score_bytes=swing_path.read_bytes(),bands_path.read_bytes(),score_path.read_bytes()
    swing,score=json.loads(swing_bytes),json.loads(score_bytes)
    ref=hashlib.sha256(score_bytes).hexdigest()
    fps=score["fps"]
    if swing["reference_sha256"]!=ref or swing["bands_sha256"]!=hashlib.sha256(bands_bytes).hexdigest() or swing["fps"]!=fps or fps!=60:
        raise ValueError("wrong source or frame clock")
    a=np.asarray(score["frames"],dtype=float)
    bands=np.loadtxt(bands_path)
    if len(bands)!=len(a) or bands.shape[1]<3:
        raise ValueError("wrong studio feature stream")
    state=0.
    mid=[]
    for row in bands:
        state+=(row[1]-state)*.018
        mid.append(state)
    mid=np.asarray(mid)
    i=np.arange(396*fps,round(400.95*fps))
    t=i/fps
    u=np.clip((t-396)/3.,0,1)
    phase=swing["anchor_phase"]+4.8+.6*(u-7*u**5+14*u**6-10*u**7+2.5*u**8)
    phase_error=float(np.max(abs(phase-a[i,5])))
    j=np.arange(396*fps,round(405.3*fps))
    t=j/fps
    saturation=np.where(t<400.95,.78*(1-ease((t-397.2)/3.75)),.78*ease((t-400.95)/.55))
    saturation_error=float(np.max(abs(saturation-a[j,6])))
    k=np.arange(round(400.95*fps),round(405.3*fps))
    time=k/fps
    fill_baseline=7.5+.69+.07*mid[k]+.20*bands[k,2]
    offset=phase[-1]-fill_baseline[0]
    offset-=round(offset)
    fill_phase=fill_baseline+offset*(1-ease((time-400.95)/1.25))
    fill_phase_error=float(np.max(abs(fill_phase-a[k,5])))
    if max(phase_error,saturation_error,fill_phase_error)>1e-12:
        raise ValueError(f"stored Human palette differs: {phase_error}, {saturation_error}")
    out={"version":1,"fps":fps,"reference_sha256":ref,"swing_phase_sha256":hashlib.sha256(swing_bytes).hexdigest(),
         "phase_first_frame":int(i[0]),"phase_end_frame_exclusive":int(i[-1]+1),"phase":phase.tolist(),
         "phase_source":{"start_seconds":396.,"anchor_offset_cycles":4.8,"initial_rate_cycles_per_second":.2,"slowdown_seconds":3.,"kind":"integrated_septic_slowdown"},
         "fill_phase_first_frame":int(k[0]),"fill_phase_end_frame_exclusive":int(k[-1]+1),"fill_phase":fill_phase.tolist(),
         "fill_phase_source":{"baseline_mid_smoothed":mid[k].tolist(),"baseline_high_rms":bands[k,2].tolist(),
                              "mid_gain":.07,"high_gain":.20,"phase_offset":float(offset),"restore_seconds":1.25,"restore_shape":"septic_smoothstep"},
         "saturation_first_frame":int(j[0]),"saturation_end_frame_exclusive":int(j[-1]+1),"saturation":saturation.tolist(),
         "saturation_source":{"base":.78,"fade_start":397.2,"fade_duration":3.75,"restore_start":400.95,"restore_duration":.55,"shape":"septic_smoothstep"},
         "bands_sha256":hashlib.sha256(bands_bytes).hexdigest(),
         "verification":{"phase_error":phase_error,"fill_phase_error":fill_phase_error,"saturation_error":saturation_error},
         "limitations":"Stored score fields only; actual displayed color also uses continuous-time rehearsal palette/wavelength overlays. Phase after 405.3 is not represented here."}
    output_path.write_text(json.dumps(out,separators=(",", ":"))+"\n",encoding="utf-8")
    print(json.dumps(out["verification"]))


if __name__=="__main__":main()
