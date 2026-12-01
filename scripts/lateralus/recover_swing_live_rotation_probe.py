"""Capture a diagnostic Swing target change through the historical live shot.

Requires the original instrumented generator and apply-live-spiral outputs.
This counterfactual is evidence, not an editable or live-safe processor.
"""
import hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
p=Path(sys.argv[1]); output=Path(sys.argv[2]);score_raw=(ROOT/'docs/research/lateralus/choreography-snapshot.json').read_bytes()
def load(name):
    raw=(p/name).read_bytes();return raw,np.asarray(json.loads(raw)['frames'])
reference=np.asarray(json.loads(score_raw)['frames'])
base_raw,base=load('audit-swing-live-default.json');edited_raw,edited=load('audit-swing-live-output.json')
gen_raw,gen=load('audit-swing-rotation-default.json');change_raw,change=load('audit-swing-rotation-edited.json')
first=483*60
live=json.loads((ROOT/'docs/research/lateralus/live-spiral-inputs.json').read_bytes());end=live['first_frame']+len(live['base_frames'])
if hashlib.sha256(gen_raw).hexdigest()!='dba11313a1198f6a128a2df9075bfa2f306b8cdc09db1553daf5cd075c39e4c6':raise ValueError('generator mismatch')
if np.max(abs(base[first:end][:,[0,1,2,3,4,9]]-reference[first:end][:,[0,1,2,3,4,9]]))!=0:raise ValueError('historical live shot mismatch')
if np.max(abs(np.delete(change-gen,9,axis=1)))!=0:raise ValueError('generator changed non-rotation channels')
d=edited[first:end][:,[2,3,9]]-base[first:end][:,[2,3,9]]
idx=int(np.argmax(np.linalg.norm(d[:,:2],axis=1)))
artifact={'version':1,'reference_sha256':hashlib.sha256(score_raw).hexdigest(),'generator_default_sha256':hashlib.sha256(gen_raw).hexdigest(),'generator_probe_sha256':hashlib.sha256(change_raw).hexdigest(),'live_default_sha256':hashlib.sha256(base_raw).hexdigest(),'live_probe_sha256':hashlib.sha256(edited_raw).hexdigest(),'target_reference':-1.1,'target_probe':-1.2,'first_frame':first,'end_frame_exclusive':end,'deltas_center_re_im_rotation':d.tolist(),'max_center_component':float(np.max(abs(d[:,:2]))),'max_center_time':(first+idx)/60,'max_rotation':float(np.max(abs(d[:,2]))),'limitations':'Single recorded counterfactual; not an editable mapping or proof of branch stability. Subsequent closing/other edits require separate verification.'}
output.write_text(json.dumps(artifact,separators=(',',':'))+'\n')
print('Captured',len(d),'frames; center component max',artifact['max_center_component'],'rotation max',artifact['max_rotation'])
