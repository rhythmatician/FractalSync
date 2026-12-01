"""Replay original bridge anchor gain through Swing and Human fill."""
import json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];p=ROOT/'docs/research/lateralus'
def read(name):
 raw=(p/name).read_bytes();return raw,json.loads(raw)
def sha(b):return hashlib.sha256(b).hexdigest()
braw,b=read('bridge-phase-components.json');sraw,s=read('swing-phase-components.json');hraw,h=read('human-palette-score.json');score_raw,score=read('choreography-snapshot.json')
if len({b['reference_sha256'],s['reference_sha256'],h['reference_sha256'],sha(score_raw)})!=1:raise ValueError('score source mismatch')
frames=np.asarray(score['frames']);freeze=np.asarray(b['freeze_weight']);gen=np.asarray(b['generator_phase'])+b['carried_chorus_cycles'];late=np.asarray(b['late_ramp']);anchor=b['anchor_phase'];mid=b['anchor_source']['smoothed_mid']
bridge=gen+(anchor-gen)*freeze+late
swing=np.asarray(s['phase']);held=np.asarray(h['phase']);fs=h['fill_phase_source'];base=7.5+.69+.07*np.asarray(fs['baseline_mid_smoothed'])+.20*np.asarray(fs['baseline_high_rms']);offset=held[-1]-base[0];offset-=round(float(offset))
t=np.arange(h['fill_phase_first_frame'],h['fill_phase_end_frame_exclusive'])/60
u=np.clip((t-400.95)/1.25,0,1);w=1-u**4*(35+u*(-84+u*(70-20*u)));fill=base+offset*w
reference=np.concatenate((bridge,swing,held,fill));first=289*60;end=405*60+18
error=float(np.max(abs(reference-frames[first:end,5])))
if error>1e-11:raise ValueError(f'original phase mismatch {error}')
raw_offset=float(held[-1]-base[0]);branch=round(raw_offset)
def delta(g):
 shift=(g-.05)*mid;new_offset=raw_offset+shift-round(raw_offset+shift);fill_delta=(new_offset-offset)*w
 return np.concatenate((shift*freeze,np.full(len(swing)+len(held),shift),fill_delta))
source={'version':1,'reference_sha256':sha(score_raw),'bridge_sha256':sha(braw),'swing_sha256':sha(sraw),'human_sha256':sha(hraw),'fps':60,'first_frame':first,'end_frame_exclusive':end,'mid_at_300':mid,'reference_gain':.05,'reference_fill_unwrapped_offset':raw_offset,'freeze':freeze.tolist(),'reference_phase':reference.tolist(),'validation':{'baseline_max_error':error},'scope':'Recorded future studio sample; changes Human alignment; frozen offline video separate.'}
(p/'bridge-phase-anchor-inputs.json').write_text(json.dumps(source,separators=(',',':'))+'\n')
probe={'reference_sha256':sha(score_raw),'first_frame':first,'gains':[0.,.1],'deltas':[delta(0.).tolist(),delta(.1).tolist()]}
(p/'bridge-phase-anchor-probe.json').write_text(json.dumps(probe,separators=(',',':'))+'\n')
print('verified frames',len(reference),'baseline error',error,'fill branch margin',.5-abs(raw_offset-branch))
