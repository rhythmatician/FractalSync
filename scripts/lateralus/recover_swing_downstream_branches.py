"""Audit the historical finale time warp and roll branch for one generator trial."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.interpolate import make_interp_spline
ROOT=Path(__file__).resolve().parents[2]
p=Path(sys.argv[1]);out=Path(sys.argv[2])
def digest(raw):return hashlib.sha256(raw).hexdigest()
def score(name):
    raw=(p/name).read_bytes();return raw,np.asarray(json.loads(raw)['frames'])
raw,base=score('audit-swing-rotation-default.json');probe_raw,probe=score('audit-swing-rotation-edited.json')
if digest(raw)!='dba11313a1198f6a128a2df9075bfa2f306b8cdc09db1553daf5cd075c39e4c6':raise ValueError('generator identity mismatch')
approved_raw=(ROOT/'docs/research/lateralus/choreography-snapshot.json').read_bytes();approved=np.asarray(json.loads(approved_raw)['frames'])
w=json.loads((ROOT/'docs/research/lateralus/finale-camera-warp.json').read_bytes());source=np.asarray(w['source_rotation']);first=w['source_first_frame']
prewarp=float(np.max(abs(source-base[first:first+len(source),9])))
def ease(x):
 u=np.clip(x,0,1);return u**4*(35+u*(-84+u*(70-20*u)))
def warp(track):
 i=np.arange(round(437.5*60),round(440*60)+1);t=i/60
 shift=.75*ease((t-437.5)/.75)*(1-ease(t-439))
 x=(t+shift)*60;a=np.floor(x).astype(int);f=x-a
 return track[a]*(1-f)+track[a+1]*f
j=np.arange(round(437.5*60),round(440*60)+1)
warp_error=float(np.max(abs(warp(base[:,9])-approved[j,9])))
d=json.loads((ROOT/'docs/research/lateralus/live-spiral-inputs.json').read_bytes());offline_t=np.asarray(d['offline_time']);sec=d['first_frame']/60-offline_t[0]
offline=float(make_interp_spline(offline_t-offline_t[0],np.asarray(d['offline_rotation']),k=5)(sec));incoming=float(d['base_frames'][0][5]);idx=d['first_frame'];incoming_probe=incoming+(probe[idx,9]-base[idx,9]);tau=2*np.pi
branch=lambda a:round((a-offline)/tau)
branch_error=branch(incoming)!=branch(incoming_probe)
margin=(.5-abs((incoming-offline)/tau-branch(incoming)))*tau
angle=base[527*60,9];angle_probe=probe[527*60,9];vertical=np.pi/2
axis=lambda a:round((a-vertical)/np.pi)
axis_error=axis(angle)!=axis(angle_probe)
axis_margin=(.5-abs((angle-vertical)/np.pi-axis(angle)))*np.pi
if max(prewarp,warp_error)>1e-11 or branch_error or axis_error:raise ValueError('reference or probe branch mismatch')
result={'version':1,'generator_default_sha256':digest(raw),'generator_probe_sha256':digest(probe_raw),'reference_sha256':digest(approved_raw),'reference_target':-1.1,'probe_target':-1.2,'warp_frames':len(j),'prewarp_source_max_error':prewarp,'warp_approved_max_error':warp_error,'warp_probe_delta_range':[float(np.min(warp(probe[:,9])-warp(base[:,9]))),float(np.max(warp(probe[:,9])-warp(base[:,9])))],'live_incoming_roll':incoming,'live_probe_roll':float(incoming_probe),'live_roll_branch':branch(incoming),'live_reference_branch_margin_radians':float(margin),'closing_incoming_roll':float(angle),'closing_probe_roll':float(angle_probe),'closing_axis_branch':axis(angle),'closing_reference_branch_margin_radians':float(axis_margin),'limits':'Single target counterfactual only. Branch margins are in incoming roll, not target-coefficient space; edited seed or other camera changes invalidate them.'}
out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
