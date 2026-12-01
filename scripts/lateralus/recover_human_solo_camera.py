"""Recover historical Human drum-fill and guitar-solo camera motion."""
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


def main():
    before_path, runaway_path, generator_path, score_path, output_path = map(Path, sys.argv[1:6])
    inputs = [p.read_bytes() for p in (before_path, runaway_path, generator_path, score_path)]
    before, runaway, generator, score = map(json.loads, inputs)
    fps = score["fps"]
    if fps != 60 or any(x["fps"] != fps for x in (before,runaway,generator)):
        raise ValueError("unexpected frame clock")
    old, run, gen, approved = (np.asarray(x["frames"],dtype=float) for x in (before,runaway,generator,score))
    if any(x.shape != approved.shape for x in (old,run,gen)):
        raise ValueError("different score lengths")
    time = np.arange(len(old))/fps
    def ease(x):
        u = np.clip(x,0,1)
        return u**4*(35-84*u+70*u*u-20*u**3)
    fill = 400.95
    old_fill = next(t for t, name in before["cues"] if name == "Human - drum fill")
    shift = fill-old_fill
    indices = np.flatnonzero((time>=fill)&(time<405.3))
    clock = (time[indices]-shift)*fps
    lo = np.floor(clock).astype(int)
    f = (clock-lo)[:,None]
    replay = old[lo]*(1-f)+old[lo+1]*f
    blend = ease((time[indices]-404)/1.3)
    replay += (old[indices]-replay)*blend[:,None]
    # Reproduce the later outgoing seed motion and fixed-point center tracking.
    held = np.flatnonzero((time>=399)&(time<fill))
    u = (time[held]-399)/1.95
    start = complex(*run[round(399*fps),:2])
    dest = complex(*run[round(401.1*fps),:2])
    direction = (dest-start)/abs(dest-start)
    seed = start+direction*.012*u**3
    root = lambda z: -.5*(1+np.sqrt(-3-4*z))
    held_center = complex(*run[round(399*fps),2:4])+root(seed)-root(start)
    j = np.flatnonzero((time>=fill)&(time<401.35))
    dt = time[j]-fill
    u0 = (time[held[-1]]-399)/1.95
    velocity = direction*.012*3*u0**2/1.95
    candidate = seed[-1]+velocity*(dt+1/fps)
    w = ease(dt/.4)
    old_seed = run[j,0]+1j*run[j,1]
    new_seed = candidate+(old_seed-candidate)*w
    center = held_center[-1]+root(new_seed)-root(seed[-1])
    old_center = run[j,2]+1j*run[j,3]
    center += (old_center-center)*w
    replay[:len(j),2], replay[:len(j),3] = center.real, center.imag
    errors = np.max(np.abs(replay[:,[2,3,4,9]]-approved[indices][:,[2,3,4,9]]),axis=0)
    # The generator supplies the stateful rotation and entrance transition.
    solo = np.flatnonzero((time>=405.3)&(time<437.5))
    solo_errors = np.max(np.abs(gen[solo][:,[2,3,4,9]]-approved[solo][:,[2,3,4,9]]),axis=0)
    hold = np.flatnonzero((time>=406.)&(time<437.5))
    period = 4*3*.705881
    raw = lambda age: .2*np.sin(2*np.pi*age/period)+.46*age
    hold_rotation = gen[406*fps,9]+raw(time[hold]-405.3)-raw(.7)
    hold_error = float(np.max(np.abs(hold_rotation-approved[hold,9])))
    if max(*errors,*solo_errors,hold_error)>1e-12:
        raise ValueError(f"camera does not match approved: {errors}, {solo_errors}")
    pairs = [[float(r[2]),float(r[3]),float(r[4]),float(r[9])] for r in replay]
    intro = gen[round(405.3*fps):406*fps][:,[2,3,4,9]].tolist()
    source_first=int(np.floor(np.min(clock)))-1
    source_end=int(indices[-1])+2
    out = {"version":1,"reference_sha256":hashlib.sha256(inputs[3]).hexdigest(),
           "before_sha256":hashlib.sha256(inputs[0]).hexdigest(),"runaway_sha256":hashlib.sha256(inputs[1]).hexdigest(),
           "generator_sha256":hashlib.sha256(inputs[2]).hexdigest(),"fps":fps,
           "fill_first_frame":int(indices[0]),"fill_camera":pairs,
           "fill_source_first_frame":source_first,
           "fill_source_camera":old[source_first:source_end][:,[2,3,4,9]].tolist(),
           "fill_clock":{"old_cue_seconds":old_fill,"new_cue_seconds":fill,"shift_seconds":shift,
                         "restore_start":404.,"restore_end":405.3,"shape":"septic_smoothstep"},
           "tracked_release":{"start":fill,"end":401.35,"landmark":"repelling_fixed_point","source":"session command 39988",
                              "anchor_seed":[float(seed[-1].real),float(seed[-1].imag)],
                              "anchor_center":[float(held_center[-1].real),float(held_center[-1].imag)],
                              "seed":[[float(z.real),float(z.imag)] for z in new_seed],
                              "prior_center":[[float(z.real),float(z.imag)] for z in old_center],
                              "release_weight":w.tolist()},
           "solo_intro_first_frame":round(405.3*fps),"solo_intro_camera":intro,
           "solo_hold":{"start":406.,"end":437.5,"center":[0.,0.],"zoom":3.7,
                        "rotation_state_at_start":float(gen[406*fps,9]),"age_origin":405.3,
                        "linear_rate":.46,"wave_amplitude":.2,"wave_period":4*3*.705881},
           "audio_drive":"none directly on camera channels in this verified passage",
           "verification":{"fill_max_errors_center_zoom_rotation":errors.tolist(),"solo_max_errors_center_zoom_rotation":solo_errors.tolist(),"analytic_hold_rotation_error":hold_error}}
    output_path.write_text(json.dumps(out,separators=(",", ":"))+"\n",encoding="utf-8")
    print(json.dumps(out["verification"]))


if __name__ == "__main__":
    main()
