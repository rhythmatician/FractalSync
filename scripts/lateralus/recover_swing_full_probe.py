"""Recorded original-generator/shot counterfactual through full Swing handoff."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
from recover_swing_human_rotation import retime,ease
ROOT=Path(__file__).resolve().parents[2];p=Path(sys.argv[1]);out=Path(sys.argv[2])
def data(n):
 raw=(p/n).read_bytes();return raw,np.asarray(json.loads(raw)['frames'])
target=float(sys.argv[3]) if len(sys.argv)>3 else -1.2
raw,a=data('audit-swing-rotation-default.json');r,b=data('audit-swing-rotation-plus.json' if target==-1.0 else 'audit-swing-rotation-edited.json')
if hashlib.sha256(raw).hexdigest()!='dba11313a1198f6a128a2df9075bfa2f306b8cdc09db1553daf5cd075c39e4c6':raise ValueError('generator mismatch')
score_raw=(ROOT/'docs/research/lateralus/choreography-snapshot.json').read_bytes();score=np.asarray(json.loads(score_raw)['frames']);pre=json.loads((p/'lateralus-before-human-silver.json').read_bytes());cue=next(t for t,l in pre['cues'] if l=='Human - drum fill')
def edit(track):
 track=retime(track,401.,401.-cue,404.2,1.1);track=retime(track,400.95,-.05,404.,1.3);track=retime(track,400.95,0.,404.,1.3)
 old=track.copy();i=np.arange(round(437.5*60),round(440*60)+1);t=i/60;shift=.75*ease((t-437.5)/.75)*(1-ease(t-439));x=(t+shift)*60;lo=np.floor(x).astype(int);f=x-lo;track[i]=old[lo]*(1-f)+old[lo+1]*f
 return track
old=edit(a[:,9]);new=edit(b[:,9]);diff=new-old
live_raw,live=data('audit-swing-live-default.json');edited_raw,edited=data('audit-swing-live-plus-output.json' if target==-1.0 else 'audit-swing-live-output.json');geo=json.loads((ROOT/'docs/research/lateralus/swing-live-roll-geometry.json').read_bytes());first=geo['first_frame'];end=first+len(geo['reference_input_roll'])
if np.max(abs(live[first:end][:,[2,3,9]]-score[first:end][:,[2,3,9]]))!=0:raise ValueError('live original mismatch')
start=372*60;stop=531*60+1;outarr=np.zeros((stop-start,3));outarr[:,2]=diff[start:stop];outarr[first-start:end-start]=edited[first:end][:,[2,3,9]]-live[first:end][:,[2,3,9]]
artifact={'version':1,'reference_sha256':hashlib.sha256(score_raw).hexdigest(),'generator_sha256':hashlib.sha256(raw).hexdigest(),'edited_generator_sha256':hashlib.sha256(r).hexdigest(),'live_default_sha256':hashlib.sha256(live_raw).hexdigest(),'live_edited_sha256':hashlib.sha256(edited_raw).hexdigest(),'fps':60,'first_frame':start,'end_frame_exclusive':stop,'target':target,'deltas':outarr.tolist(),'limits':'One fixed-source counterfactual only; excludes offline insert/export.'}
out.write_text(json.dumps(artifact,separators=(',',':'))+'\n');print('captured full probe frames',len(outarr))
