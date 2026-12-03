"""Recover the pre-wind finale lens and separate low-band kick Drive."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def smooth(x):
    u=np.clip(x,0,1)
    return u*u*u*(10+u*(-15+6*u))


def main():
    bands_path,generator_path,score_path,output_path=map(Path,sys.argv[1:5])
    raw=[p.read_bytes() for p in (bands_path,generator_path,score_path)]
    bands=np.loadtxt(bands_path)
    generator,score=map(json.loads,raw[1:])
    fps=score["fps"]
    g,a=(np.asarray(x["frames"],dtype=float) for x in (generator,score))
    if fps!=60 or generator["fps"]!=fps or len(bands)!=len(a) or g.shape!=a.shape:
        raise ValueError("incompatible frame clocks")
    time=np.arange(len(a))/fps
    body=pulse=0.
    attack=[]
    for row in bands:
        body+=(row[0]-body)*.09
        hit=np.clip((row[0]-body-.09)/.62,0,1)
        pulse=max(hit,.84*pulse)
        attack.append(pulse)
    attack=np.asarray(attack)
    # Include the neighboring wind frames required by the symmetric smoother.
    idx=np.flatnonzero((time>=439.7)&(time<484.))
    times=time[idx]
    push=smooth((times-449.97)/1.9)
    creep=2.2**smooth((times-449.97)/(483.21-449.97))
    authored=(1.35+(2.8-1.35)*push)*creep
    wind_age=np.maximum(times-483.21,0.)
    approach=np.clip((times-483.21)/(494.-483.21),0,1)
    early_dive=smooth(approach+.60*approach*(1-approach))
    wind_zoom=4.2*(3000./4.2)**early_dive
    wind_offset=(2.8*2.2-4.2)*(1-smooth(wind_age/6.))
    authored+=(wind_zoom+wind_offset-authored)*smooth((times-483.21)/2.8)
    pulse_gain=smooth((times-439.)/.45)*(1-smooth(times-(483.21-1.)))
    drive=1+.32*attack[idx]*pulse_gain
    raw_zoom=authored*drive
    # Generator smoothing is a symmetric nine-tap convolution of log zoom;
    # retain its separate linear contributions from log base and log Drive.
    offset=int(idx[0])
    i=np.flatnonzero((time>=440.)&(time<483.21))
    weights=np.array([1.,8.,28.,56.,70.,56.,28.,8.,1.])/256.
    log_base=np.log(authored)
    log_drive=np.log(drive)
    out_base=log_base[i-offset].copy()
    out_drive=log_drive[i-offset].copy()
    smooth_idx=i[time[i]>=449.97]
    local=smooth_idx-offset
    taps=local[:,None]+(np.arange(9)*11-44)[None,:]
    mix=.65*smooth((time[smooth_idx]-449.97)/1.5)
    out_base[time[i]>=449.97]+=(np.sum(log_base[taps]*weights,axis=1)-log_base[local])*mix
    out_drive[time[i]>=449.97]+=(np.sum(log_drive[taps]*weights,axis=1)-log_drive[local])*mix
    zoom=np.exp(out_base+out_drive)
    zoom_error=float(np.max(abs(zoom-a[i,4])))
    center_error=float(np.max(abs(a[i,2:4])))
    # Reproduce the original stateful rotation loop from the known pre-vocal
    # state; its gate evaluates raw zoom before the later symmetric filter.
    turn=lambda v:1.5*smooth((v-449.97)/(483.21-449.97))+.28*np.maximum(v-(483.21-2),0.)**2/(np.maximum(v-(483.21-2),0.)+.5)
    rendered=float(g[round(449.97*fps)-1,9])
    rotation_hold=rendered
    hold_idx=i[time[i]<449.97]
    hold_error=float(np.max(abs(a[hold_idx,9]-rotation_hold)))
    previous_rotation=0.
    previous_zoom=raw_zoom[round(449.97*fps)-1-offset]
    rindex=np.flatnonzero((time>=449.97)&(time<483.21))
    rotation=[]
    for k in rindex:
        desired=float(turn(time[k]))
        current_zoom=raw_zoom[k-offset]
        vocal=time[k]<449.97+1.9
        if vocal or (current_zoom>=2.5 and previous_zoom>=2.5):
            delta=np.clip(desired-previous_rotation,-.032,.032)
            rendered+=delta*(1. if vocal else smooth((current_zoom-2.5)/.25))
        previous_rotation,previous_zoom=desired,current_zoom
        rotation.append(rendered)
    rotation=np.asarray(rotation)
    rotation_error=float(np.max(abs(rotation-a[rindex,9])))
    if max(zoom_error,center_error,rotation_error,hold_error)>1e-11:
        raise ValueError(f"finale camera mismatch: {zoom_error} {center_error} {rotation_error}")
    out={"version":1,"fps":fps,"reference_sha256":hashlib.sha256(raw[2]).hexdigest(),
         "bands_sha256":hashlib.sha256(raw[0]).hexdigest(),"generator_sha256":hashlib.sha256(raw[1]).hexdigest(),
         "first_frame":int(i[0]),"end_frame_exclusive":int(i[-1]+1),"center":[0.,0.],
         "authored_zoom":np.exp(out_base).tolist(),"kick_multiplier":np.exp(out_drive).tolist(),"final_zoom":zoom.tolist(),
         "rotation_hold":rotation_hold,"rotation_first_frame":int(rindex[0]),"rotation":rotation.tolist(),
         "smoothing":{"start":449.97,"tap_offsets_frames":[-44,-33,-22,-11,0,11,22,33,44],"weights":weights.tolist(),"maximum_mix":.65,"space":"log_zoom","noncausal":True},
         "verification":{"zoom_error":zoom_error,"center_error":center_error,"rotation_error":rotation_error,"rotation_hold_error":hold_error},
         "limitations":"439–440 is the separately recovered camera time warp. Initial rotation is captured from the original generator state. Smoothing uses future samples and is a studio arrangement, not a causal live processor. The recovered wind formula supplies neighboring smoothing samples; the live spiral camera starts at 483.21 and is a separate coupled operation."}
    output_path.write_text(json.dumps(out,separators=(",", ":"))+"\n",encoding="utf-8")
    print(json.dumps(out["verification"]))


if __name__=="__main__":
    main()
