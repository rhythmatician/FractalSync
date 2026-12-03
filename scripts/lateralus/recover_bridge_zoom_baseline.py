"""Recover original bridge zoom revisions and recorded CycleBank replacement."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def main():
    generator_path, trace_path, score_path, output_path=map(Path,sys.argv[1:5])
    raw=[p.read_bytes() for p in (generator_path,trace_path,score_path)]
    generator,trace,score=map(json.loads,raw)
    fps=score["fps"]
    ref=hashlib.sha256(raw[2]).hexdigest()
    if fps!=60 or generator["fps"]!=fps or trace["fps"]!=fps or trace["reference_sha256"]!=ref:
        raise ValueError("wrong score or frame clock")
    base=np.asarray(generator["frames"],dtype=float)
    approved=np.asarray(score["frames"],dtype=float)
    if base.shape!=approved.shape:
        raise ValueError("score frame counts differ")
    indices=np.arange(289*fps,round(371.2*fps))
    time=indices/fps
    beats=(time-289.)/(.705881*.5)
    five=.5+.5*np.cos(2*np.pi*beats/5.)
    six=.5+.5*np.cos(2*np.pi*beats/6.)
    narrow=five**6
    # Generator: section 11 has no hats; sections 12–15 use the fifth-power
    # pulse. Each section transition geometrically joins the previous scene's
    # zoom sampled just before its cue to the current timed pulse.
    cues=np.array([289.,297.,305.,322.,20327/60.,372.])
    section=np.searchsorted(cues,time,side="right")-1
    timed_zoom=1.35+.1*narrow*(section>=1)
    previous_phase=(cues[section]-1e-7-289.)/(.705881*.5)
    previous_five=.5+.5*np.cos(2*np.pi*previous_phase/5.)
    previous_zoom=np.where(section<=1,1.35,1.35+.1*previous_five**6)
    transition=np.clip((time-cues[section])/.7,0,1)
    transition=transition**3*(10+transition*(-15+6*transition))
    generator_authored=previous_zoom*(timed_zoom/previous_zoom)**transition
    generator_error=float(np.max(abs(generator_authored-base[indices,4])))
    u=np.clip((time-289.)/.5,0,1)
    early_fade=u**4*(35+u*(-84+u*(70-20*u)))
    early=time<297.
    first_revision=np.where(early,.1*six*early_fade,.1*(five-narrow))
    second_revision=np.where(early,0.,.1*(six-five))
    baseline=base[indices,4]+first_revision
    baseline+=second_revision
    chosen=np.asarray(trace["selected_mode_trace"],dtype=float)
    selected=np.interp(time,chosen[:,0],chosen[:,1])
    recorded=np.asarray(trace["phase_at_frame"],dtype=float)
    if np.max(abs(selected[:len(recorded)]-recorded))>1e-12:
        raise ValueError("selected mode trace differs from verified phase")
    breath=.5+.5*np.cos(selected)
    u=np.clip((time-289.)/.75,0,1)
    fade=u**4*(35+u*(-84+u*(70-20*u)))
    cyclebank_correction=.1*(breath-six)*fade
    final=baseline+cyclebank_correction
    factored_final=((generator_authored+first_revision)+second_revision)+cyclebank_correction
    errors={"generator_formula":generator_error,"baseline_vs_saved_pre_edit":float(np.max(abs(baseline[:len(recorded)]-np.asarray(trace["pre_edit_zoom"])))),
            "final_zoom":float(np.max(abs(final-approved[indices,4]))),
            "fully_factored_zoom":float(np.max(abs(factored_final-approved[indices,4])))}
    if max(errors.values())>1e-12:
        raise ValueError(f"bridge zoom mismatch: {errors}")
    out={"version":1,"fps":fps,"reference_sha256":ref,"generator_sha256":hashlib.sha256(raw[0]).hexdigest(),
         "cyclebank_sha256":hashlib.sha256(raw[1]).hexdigest(),"first_frame":int(indices[0]),"end_frame_exclusive":int(indices[-1]+1),
         "generator_zoom":base[indices,4].tolist(),"generator_timed_zoom":timed_zoom.tolist(),
         "generator_transition_from":previous_zoom.tolist(),"generator_transition_weight":transition.tolist(),
         "generator_authored":generator_authored.tolist(),"first_revision":first_revision.tolist(),"second_revision":second_revision.tolist(),
         "six_breath":six.tolist(),"cyclebank_phase":selected.tolist(),"cyclebank_replacement":cyclebank_correction.tolist(),
         "final_zoom":final.tolist(),"verification":errors,
         "source":"Original generator; session commands 39449, 39483, 39502, 39572. CycleBank phase is selected from pinned studio audio, not a live signal.",
         "limitations":"Original generator uses timed rhythmic pulses and scene-transition joins; recorded CycleBank mode selection interpolation is not a causal runtime CycleBank selector. Spline begins at 371.2 seconds."}
    output_path.write_text(json.dumps(out,separators=(",", ":"))+"\n",encoding="utf-8")
    print(json.dumps(errors))


if __name__=="__main__":main()
