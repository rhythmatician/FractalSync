"""Recorded 1.45x generator, historical spline and live-shot counterfactual."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
from recover_swing_human_rotation import retime,ease
ROOT=Path(__file__).resolve().parents[2];p=Path(sys.argv[1]);out=Path(sys.argv[2]);small=len(sys.argv)>3 and sys.argv[3]=='small';D=ROOT/'docs/research/lateralus'
def data(name):
 raw=(p/name).read_bytes();return raw,np.asarray(json.loads(raw)['frames'])
raw,base=data('audit-mapping-generator.json');probe_raw,probe=data('audit-bridge-zoom-small.json' if small else 'audit-bridge-zoom-plus.json');shot_raw,shot=data('audit-swing-live-default.json');changed_raw,changed=data('audit-bridge-live-small-output.json' if small else 'audit-bridge-live-output.json')
bridge=json.loads((D/('bridge-zoom-gate-small-probe.json' if small else 'bridge-zoom-gate-probe.json')).read_bytes());score_raw=(D/'choreography-snapshot.json').read_bytes();score=np.asarray(json.loads(score_raw)['frames']);geo=json.loads((D/'swing-live-roll-geometry.json').read_bytes())
if hashlib.sha256(raw).hexdigest()!=bridge['generator_sha256'] or hashlib.sha256(probe_raw).hexdigest()!=bridge['probe_sha256']:raise ValueError('counterfactual generator mismatch')
def edit(track):
 track=retime(track,401.,401.-399.78333333333336,404.2,1.1);track=retime(track,400.95,-.05,404.,1.3);track=retime(track,400.95,0.,404.,1.3)
 old=track.copy();i=np.arange(round(437.5*60),round(440*60)+1);t=i/60;shift=.75*ease((t-437.5)/.75)*(1-ease(t-439));x=(t+shift)*60;j=np.floor(x).astype(int);f=x-j;track[i]=old[j]*(1-f)+old[j+1]*f
 return track
diff=edit(probe[:,9])-edit(base[:,9]);start=289*60;stop=531*60+1;outarr=np.zeros((stop-start,4));outarr[:,3]=diff[start:stop];outarr[:len(bridge['bridge_generator_zoom_delta']),2]=bridge['bridge_generator_zoom_delta'];spline=np.asarray(bridge['swing_spline_probe_zoom']);a=22272-start;outarr[a:a+len(spline),2]=spline-score[22272:22560,4]
first=geo['first_frame'];end=first+len(geo['rim_factor']);outarr[first-start:end-start,[0,1,3]]=changed[first:end][:,[2,3,9]]-shot[first:end][:,[2,3,9]]
result={'version':1,'reference_sha256':hashlib.sha256(score_raw).hexdigest(),'generator_sha256':hashlib.sha256(raw).hexdigest(),'probe_sha256':hashlib.sha256(probe_raw).hexdigest(),'live_default_sha256':hashlib.sha256(shot_raw).hexdigest(),'live_probe_sha256':hashlib.sha256(changed_raw).hexdigest(),'fps':60,'first_frame':start,'end_frame_exclusive':stop,'base_reference':1.35,'base_probe':1.36 if small else 1.45,'deltas':outarr.tolist(),'limits':'Single source-bound 1.45x studio counterfactual; offline footage excluded.'}
out.write_text(json.dumps(result,separators=(',',':'))+'\n');print('frames',len(outarr))
