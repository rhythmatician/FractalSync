"""Verify original Solo2 angular-rate source and generated counterfactual."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];p=Path(sys.argv[1]);out=Path(sys.argv[2]);D=ROOT/'docs/research/lateralus'
def get(name):
 raw=(p/name).read_bytes();return raw,np.asarray(json.loads(raw)['frames'])
raw,a=get('audit-mapping-generator.json');changed_raw,b=get('audit-solo2-rate-plus.json');shot_raw,shot=get('audit-swing-live-default.json');edit_raw,edit=get('audit-solo2-rate-live-output.json');source_raw=(D/'swing-long-rotation-inputs.json').read_bytes();source=json.loads(source_raw);score_raw=(D/'choreography-snapshot.json').read_bytes();score=np.asarray(json.loads(score_raw)['frames']);live=json.loads((D/'swing-live-roll-geometry.json').read_bytes())
if hashlib.sha256(raw).hexdigest()!=source['generator_sha256']:raise ValueError('generator mismatch')
def s5(x):
 u=np.clip(x,0,1);return u*u*u*(10+u*(-15+6*u))
def s7(x):
 u=np.clip(x,0,1);return u**4*(35+u*(-84+u*(70-20*u)))
i=np.arange(round(405.3*60),round(440.1*60));t=i/60;w=np.where(t>=439.,(439.-1e-7-405.3)*(1-s5((t-439.)/.7)),(t-405.3)*s5((t-405.3)/.7));old=np.asarray(source['desired']);desired=old.copy();desired[i-source['first_frame']]+=.01*w
trial=np.loadtxt(p/'audit-solo2-rate-desired.csv',delimiter=',');desired_error=float(np.max(abs(desired[i-source['first_frame']]-trial[:,0])));zoom_error=float(np.max(abs(np.asarray(source['gate_zoom'])[i-source['first_frame']]-trial[:,1])))
def recurrence(track):
 state=source['initial_rotation'];prev=source['initial_desired'];prev_z=source['initial_zoom'];out=[]
 for v,z,push in zip(track,source['gate_zoom'],source['vocal_push']):
  if push or (z>=2.5 and prev_z>=2.5):state+=np.clip(v-prev,-.032,.032)*(1. if push else s5((z-2.5)/.25))
  prev=v;prev_z=z;out.append(state)
 return np.asarray(out)
rot_error=float(np.max(abs(recurrence(desired)-b[source['first_frame']:source['end_frame_exclusive'],9])))
if max(desired_error,zoom_error,rot_error)>1e-11:raise ValueError([desired_error,zoom_error,rot_error])
def warp(x):
 old=x.copy();j=np.arange(round(437.5*60),round(440*60)+1);tj=j/60;shift=.75*s7((tj-437.5)/.75)*(1-s7(tj-439));clock=(tj+shift)*60;k=np.floor(clock).astype(int);f=clock-k;x[j]=old[k]*(1-f)+old[k+1]*f;return x
ar=warp(a[:,9].copy());br=warp(b[:,9].copy());start=round(405.3*60);end=531*60+1;rows=np.zeros((end-start,3));rows[:,2]=br[start:end]-ar[start:end];l=live['first_frame'];r=l+len(live['rim_factor']);rows[l-start:r-start]=edit[l:r][:,[2,3,9]]-shot[l:r][:,[2,3,9]]
result={'version':1,'reference_sha256':hashlib.sha256(score_raw).hexdigest(),'generator_sha256':hashlib.sha256(raw).hexdigest(),'generator_probe_sha256':hashlib.sha256(changed_raw).hexdigest(),'rotation_source_sha256':hashlib.sha256(source_raw).hexdigest(),'fps':60,'first_frame':start,'end_frame_exclusive':end,'reference_rate':.46,'probe_rate':.47,'deltas':rows.tolist(),'validation':{'desired_max_error':desired_error,'gate_max_error':zoom_error,'rotation_max_error':rot_error},'limitations':'One fixed-studio generator and live-shot counterfactual; frozen offline footage separate.'}
out.write_text(json.dumps(result,separators=(',',':'))+'\n');print(result['validation'])
