"""Recover timed Swing center and original zoom-gated rotation recurrence."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def smooth(x):
    u=np.clip(x,0,1)
    return u**3*(10+u*(-15+6*u))


def main():
    generator_path,score_path,output_path=map(Path,sys.argv[1:4])
    generator_bytes,score_bytes=generator_path.read_bytes(),score_path.read_bytes()
    generator,score=json.loads(generator_bytes),json.loads(score_bytes)
    fps=score["fps"]
    a=np.asarray(score["frames"],dtype=float)
    g=np.asarray(generator["frames"],dtype=float)
    if fps!=60 or generator["fps"]!=fps or a.shape!=g.shape:
        raise ValueError("incompatible score clock")
    t=np.arange(len(a))/fps
    first,start,end=289*fps,372*fps,399*fps
    i=np.arange(start,end)
    age=t[i]-372.
    entry=smooth(age/1.1)
    aim=smooth((age-.35)/3.2)
    center=(-.73254-.24301j)*entry*aim
    center_error=float(np.max(abs(center-(a[i,2]+1j*a[i,3]))))
    bridge_center_error=float(np.max(abs(a[first:start,2:4])))
    state=float(g[start-1,9])
    bridge_rotation_error=float(np.max(abs(a[first:start,9]-state)))
    desired=-1.1*smooth(age/27.)*entry
    previous_rotation=0.
    previous_zoom=g[start-1,4]
    rotation=[]
    for k,target in zip(i,desired):
        zoom=g[k,4]
        if zoom>=2.5 and previous_zoom>=2.5:
            state+=np.clip(target-previous_rotation,-.032,.032)*smooth((zoom-2.5)/.25)
        previous_rotation=target
        previous_zoom=zoom
        rotation.append(state)
    rotation_error=float(np.max(abs(np.asarray(rotation)-a[i,9])))
    errors={"bridge_center":bridge_center_error,"bridge_rotation":bridge_rotation_error,
            "swing_center":center_error,"swing_rotation":rotation_error}
    if max(errors.values())>1e-12:
        raise ValueError(f"camera mismatch: {errors}")
    out={"version":1,"fps":fps,"reference_sha256":hashlib.sha256(score_bytes).hexdigest(),
         "generator_sha256":hashlib.sha256(generator_bytes).hexdigest(),
         "bridge_first_frame":first,"swing_first_frame":start,"end_frame_exclusive":end,
         "bridge_center":[0.,0.],"bridge_rotation":float(g[start-1,9]),
         "fixed_target":[-.73254,-.24301],"center_entry":entry.tolist(),"center_aim":aim.tolist(),
         "desired_rotation":desired.tolist(),"gate_zoom":g[i,4].tolist(),"rotation":rotation,
         "rotation_gate":{"minimum_zoom":2.5,"full_gain_zoom":2.75,"max_radians_per_frame":.032,
                          "initial_rotation":float(g[start-1,9]),"initial_desired_rotation":0.,"initial_zoom":float(g[start-1,4])},
         "source":"Original generator: fixed camera target and zoom-gated rotation, not a tracked c landmark.",
         "limitations":"gate_zoom is the generator's pre-spline zoom and differs from visible zoom during the 371.2–376 smoothing edit; earlier rotation state is captured.",
         "verification":errors}
    output_path.write_text(json.dumps(out,separators=(",", ":"))+"\n",encoding="utf-8")
    print(json.dumps(errors))


if __name__=="__main__":main()
