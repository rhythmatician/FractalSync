"""Recover the opening camera's timed zoom and separate musical inputs."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def smooth(value):
    x = min(max(value, 0.), 1.)
    return x*x*x*(10.+x*(-15.+6.*x))


def main():
    bands_path, score_path, output_path = map(Path,sys.argv[1:4])
    band_bytes, score_bytes = bands_path.read_bytes(), score_path.read_bytes()
    bands = [[float(v) for v in row.split()] for row in band_bytes.decode("utf-8").splitlines() if row.strip()]
    score = json.loads(score_bytes)
    fps, frames = score["fps"], score["frames"]
    if fps != 60 or len(bands) != len(frames):
        raise ValueError("incompatible studio score and bands")
    crash = next((i for i in range(round(73*fps),round(75*fps))
                  if bands[i][2]>.38 and bands[i][0]>.48 and bands[i][2]-bands[i-3][2]>.12), None)
    if crash is None:
        raise ValueError("first chorus crash not detected")
    crash_time=crash/fps
    swell_start=crash_time-.62
    swell_frame=int(swell_start*fps+.5)
    progress=[]
    total=0.
    for row in bands[swell_frame:crash]:
        total+=.05+row[1]*row[1]
        progress.append(total)
    if total<=0:
        raise ValueError("missing mid-band swell")
    body=pulse=0.
    attacks=[]
    for row in bands:
        body+=(row[0]-body)*.09
        hit=min(max((row[0]-body-.09)/.62,0.),1.)
        pulse=max(hit,pulse*.84)
        attacks.append(pulse)
    end=int(np.ceil(203.55*fps-1e-9))
    bar=9*.705881/2
    recovered=[]
    errors=[0.,0.,0.]
    for i in range(end):
        time=i/fps
        if time<crash_time:
            base=.72+.10*smooth(time/30.)
            mix=smooth(progress[i-swell_frame]/total) if time>=swell_start else 0.
            zoom=base+(1.35-base)*mix
            segment="intro_mid_band_swell" if mix else "intro_timed"
            row={"frame":i,"segment":segment,"timed_zoom":base,"swell_weight":mix,"final_zoom":zoom}
        elif time<98.85:
            push=smooth((time-crash_time)/bar)*smooth((98.85-time)/.85)
            zoom=1.35*(1.72/1.35)**push
            row={"frame":i,"segment":"instrumental_chorus","push":push,"final_zoom":zoom}
        elif time<152.66:
            gain=.24*smooth((time-152.66+1.9)/.36)*(1-smooth((time-152.66-bar)/.35))
            zoom=1.35*(1+attacks[i]*gain)
            row={"frame":i,"segment":"verse_prechorus_and_leadin","authored_zoom":1.35,
                 "kick_attack":attacks[i],"kick_gain":gain,"final_zoom":zoom}
        elif time>=170.8:
            zoom=1.35
            row={"frame":i,"segment":"postchorus_and_verse2","authored_zoom":zoom,"final_zoom":zoom}
        else:
            # Chorus 1 and its time-warped tail have their own verified artifact.
            continue
        errors[0]=max(errors[0],abs(zoom-frames[i][4]))
        errors[1]=max(errors[1],abs(frames[i][2]),abs(frames[i][3]))
        errors[2]=max(errors[2],abs(frames[i][9]))
        recovered.append(row)
    if max(errors)>1e-12:
        raise ValueError(f"opening camera does not reproduce approved: {errors}")
    out={"version":1,"reference_sha256":hashlib.sha256(score_bytes).hexdigest(),
         "bands_sha256":hashlib.sha256(band_bytes).hexdigest(),"fps":fps,
         "crash_seconds":crash_time,"swell_start_seconds":swell_start,
         "center":[0.,0.],"rotation":0.,"frames":recovered,
         "verification":{"frames":len(recovered),"max_zoom_error":errors[0],"max_center_error":errors[1],"max_rotation_error":errors[2]},
         "limitations":"Excludes separately recovered Chorus 1 and tail, 152.66–170.8. Swell and kick use the pinned studio feature stream; the causal kick state uses full preceding history."}
    output_path.write_text(json.dumps(out,separators=(",", ":"))+"\n",encoding="utf-8")
    print(json.dumps(out["verification"]))


if __name__=="__main__":
    main()
