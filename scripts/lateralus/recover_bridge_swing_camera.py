"""Combine verified CycleBank, Swing spline and generator camera evidence."""
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import BPoly


def smooth7(value):
    x=min(1.,max(0.,value))
    return x**4*(35.+x*(-84.+x*(70.-20.*x)))


def main():
    trace_path,spline_path,generator_path,score_path,output_path=map(Path,sys.argv[1:6])
    raw=[p.read_bytes() for p in (trace_path,spline_path,generator_path,score_path)]
    trace,spline,generator,score=map(json.loads,raw)
    ref=hashlib.sha256(raw[3]).hexdigest()
    if trace["reference_sha256"]!=ref or spline["reference_sha256"]!=ref:
        raise ValueError("recovery inputs belong to another score")
    fps=score["fps"]
    if fps!=60 or trace["fps"]!=fps or generator["fps"]!=fps:
        raise ValueError("frame clocks differ")
    frames=np.asarray(score["frames"],dtype=float)
    gen=np.asarray(generator["frames"],dtype=float)
    if frames.shape!=gen.shape:
        raise ValueError("frame lengths differ")
    first,end=289*fps,399*fps
    error_center=float(np.max(np.abs(frames[first:end,2:4]-gen[first:end,2:4])))
    error_rotation=float(np.max(np.abs(frames[first:end,9]-gen[first:end,9])))
    phase=trace["phase_at_frame"]
    baseline=trace["pre_edit_zoom"]
    if len(phase)!=4860 or len(baseline)!=4860 or trace["first_frame"]!=first:
        raise ValueError("unexpected recorded CycleBank interval")
    bridge=[]
    bridge_error=0.
    for k,p in enumerate(phase):
        i=first+k
        time=i/fps
        entry=smooth7((time-289.)/.75)
        old=.5+.5*math.cos(2*math.pi*(time-289.)/(.705881/2)/6.)
        new=.5+.5*math.cos(p)
        correction=.1*(new-old)*entry
        zoom=baseline[k]+correction
        bridge_error=max(bridge_error,abs(zoom-frames[i,4]))
        bridge.append({"recorded_baseline_zoom":baseline[k],"cyclebank_phase":p,
                       "cyclebank_replacement":correction,"final_zoom":zoom})
    coeff=np.asarray(spline["bernstein_coefficients_log_zoom"])[:,None]
    curve=BPoly(coeff,[spline["start_seconds"],spline["end_seconds"]])
    i0=round(371.2*fps)
    i1=round(376*fps)
    derived=np.exp(curve(np.arange(i0,i1)/fps))
    spline_error=float(np.max(np.abs(derived-frames[i0:i1,4])))
    later_error=float(np.max(np.abs(gen[i1:end,4]-frames[i1:end,4])))
    errors={"bridge_zoom":bridge_error,"spline_zoom":spline_error,"later_generator_zoom":later_error,
            "center":error_center,"rotation":error_rotation}
    if max(errors.values())>1e-12:
        raise ValueError(f"camera evidence mismatch: {errors}")
    out={"version":1,"fps":fps,"reference_sha256":ref,
         "trace_sha256":hashlib.sha256(raw[0]).hexdigest(),"spline_sha256":hashlib.sha256(raw[1]).hexdigest(),
         "generator_sha256":hashlib.sha256(raw[2]).hexdigest(),
         "bridge_first_frame":first,"bridge_frames":bridge,
         "gap_first_frame":370*fps,"gap_recorded_zoom":frames[370*fps:i0,4].tolist(),
         "swing_spline_first_frame":i0,"swing_spline_end_exclusive":i1,
         "swing_generator_first_frame":i1,"swing_generator_zoom":gen[i1:end,4].tolist(),
         "center_rotation_first_frame":first,"center_rotation":[[float(r[2]),float(r[3]),float(r[9])] for r in gen[first:end]],
         "camera_tracking":"Fixed timed camera target; center is not recalculated from c in this interval.",
         "limitations":"CycleBank phase is a recorded studio selection. Pre-edit bridge zoom is retained recorded. The 370–371.2 second zoom gap is recorded rather than attributed to a recovered control. Swing center and stateful rotation are verified generator outputs, not independent fitted curves.",
         "verification":errors}
    output_path.write_text(json.dumps(out,separators=(",", ":"))+"\n",encoding="utf-8")
    print(json.dumps(errors))


if __name__=="__main__":
    main()
