"""Verify captured generator recurrence and ordered Human retimes without tmp."""
import hashlib,json
from pathlib import Path
import numpy as np
from recover_swing_human_rotation import retime
ROOT=Path(__file__).resolve().parents[2]
d=json.loads((ROOT/'docs/research/lateralus/swing-human-rotation-inputs.json').read_bytes())
raw=(ROOT/'docs/research/lateralus/choreography-snapshot.json').read_bytes()
if hashlib.sha256(raw).hexdigest()!=d['reference_sha256']:raise ValueError('score mismatch')
score=np.asarray(json.loads(raw)['frames'])[:,9]
def run(target):
    state=d['initial_rotation'];prev=d['initial_desired'];prevz=d['initial_zoom'];out=[]
    for original,slope,z in zip(d['desired'],d['target_sensitivity'],d['gate_zoom']):
        value=original+(target+1.1)*slope
        if z>=2.5 and prevz>=2.5:
            x=np.clip((z-2.5)/.25,0,1);state+=np.clip(value-prev,-.032,.032)*x*x*x*(10+x*(-15+6*x))
        prev=value;prevz=z;out.append(state)
    return np.asarray(out)
first=d['first_frame'];end=d['end_frame_exclusive']
base=run(-1.1);edited=run(d['probe_target']);probe=np.asarray(d['probe_generator_rotation'])
expected=np.asarray(d['retime_input_rotation'])
errors=[float(np.max(abs(base-expected))),float(np.max(abs(edited-probe))),float(np.max(abs(base[:399*60-first]-score[first:399*60])))]
full=score.copy();full[first:end]=expected
full=retime(full,401.,401.-d['retime_fill_time'],404.2,1.1)
full=retime(full,400.95,-.05,404.,1.3)
full=retime(full,400.95,0.,404.,1.3)
errors.append(float(np.max(abs(full[399*60:end]-score[399*60:end]))))
if max(errors)>1e-11:raise ValueError(errors)
print('Portable source, counterfactual, Swing and Human/fill parity:',errors)
