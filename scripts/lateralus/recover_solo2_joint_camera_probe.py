"""Recover joint Solo2 zoom and rotation against generated counterfactual."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];p=Path(sys.argv[1]);out=Path(sys.argv[2]);D=ROOT/'docs/research/lateralus'
def get(name):
 raw=(p/name).read_bytes();return raw,np.asarray(json.loads(raw)['frames'])
raw,a=get('audit-mapping-generator.json');changed_raw,b=get('audit-solo2-joint-camera.json');shot_raw,shot=get('audit-swing-live-default.json');edit_raw,edit=get('audit-solo2-joint-live-output.json');source_raw=(D/'swing-long-rotation-inputs.json').read_bytes();source=json.loads(source_raw);score_raw=(D/'choreography-snapshot.json').read_bytes();score=np.asarray(json.loads(score_raw)['frames']);warp=json.loads((D/'finale-camera-warp.json').read_bytes());live=json.loads((D/'swing-live-roll-geometry.json').read_bytes())
if hashlib.sha256(raw).hexdigest()!=source['generator_sha256']:raise ValueError('generator mismatch')
def s5(x):
 u=np.clip(x,0,1);return u*u*u*(10+u*(-15+6*u))
def s7(x):
 u=np.clip(x,0,1);return u**4*(35+u*(-84+u*(70-20*u)))
i=np.arange(round(405.3*60),round(440.1*60));t=i/60;weight=s5((t-405.3)/.7)*(1-s5((t-439.)/.7));old_gate=np.asarray(source['gate_zoom']);new_gate=old_gate.copy();new_gate[i-source['first_frame']]*=(3.9/3.7)**weight
actual_gate=np.loadtxt(p/'audit-solo2-zoom-gate.csv');gate_error=float(np.max(abs(actual_gate-new_gate[i-source['first_frame']])))
desired=np.asarray(source['desired']).copy();j=np.arange(round(405.3*60),round(440.1*60));tj=j/60;sensitivity=np.where(tj>=439.,(439.-1e-7-405.3)*(1-s5((tj-439.)/.7)),(tj-405.3)*s5((tj-405.3)/.7));desired[j-source['first_frame']]+=.01*sensitivity
def recurrence(gate):
 state=source['initial_rotation'];prev=source['initial_desired'];prev_z=source['initial_zoom'];out=[]
 for v,z,push in zip(desired,gate,source['vocal_push']):
  if push or (z>=2.5 and prev_z>=2.5):state+=np.clip(v-prev,-.032,.032)*(1. if push else s5((z-2.5)/.25))
  prev=v;prev_z=z;out.append(state)
 return np.asarray(out)
rot_error=float(np.max(abs(recurrence(new_gate)-b[source['first_frame']:source['end_frame_exclusive'],9])))
pre=warp['source_first_frame'];warp_source_error=max(float(np.max(abs(a[pre:pre+len(warp['source_zoom']),4]-warp['source_zoom']))),float(np.max(abs(a[pre:pre+len(warp['source_rotation']),9]-warp['source_rotation']))))
if max(gate_error,rot_error,warp_source_error)>1e-11:raise ValueError([gate_error,rot_error,warp_source_error])
def apply_warp(x):
 old=x.copy();j=np.arange(round(437.5*60),round(440*60)+1);tj=j/60;shift=.75*s7((tj-437.5)/.75)*(1-s7(tj-439));clock=(tj+shift)*60;k=np.floor(clock).astype(int);f=clock-k;x[j]=old[k]*(1-f)+old[k+1]*f;return x
az=apply_warp(a[:,4].copy());bz=apply_warp(b[:,4].copy());ar=apply_warp(a[:,9].copy());br=apply_warp(b[:,9].copy());start=round(405.3*60);end=531*60+1;rows=np.zeros((end-start,4));rows[:,2]=bz[start:end]-az[start:end];rows[:,3]=br[start:end]-ar[start:end];l=live['first_frame'];r=l+len(live['rim_factor']);rows[l-start:r-start,[0,1,3]]=edit[l:r][:,[2,3,9]]-shot[l:r][:,[2,3,9]]
original_error=float(np.max(abs(az[start:round(440.1*60)]-score[start:round(440.1*60),4])))
if original_error>1e-11:raise ValueError(f'original zoom mismatch {original_error}')
result={'version':1,'reference_sha256':hashlib.sha256(score_raw).hexdigest(),'generator_sha256':hashlib.sha256(raw).hexdigest(),'generator_probe_sha256':hashlib.sha256(changed_raw).hexdigest(),'studio_rotation_sha256':hashlib.sha256(source_raw).hexdigest(),'fps':60,'first_frame':start,'end_frame_exclusive':end,'reference_target':3.7,'probe_target':3.9,'reference_rate':.46,'probe_rate':.47,'deltas':rows.tolist(),'validation':{'gate_max_error':gate_error,'rotation_max_error':rot_error,'warp_source_max_error':warp_source_error,'approved_zoom_max_error':original_error},'limitations':'Single fixed-studio generator and live-shot counterfactual; frozen offline footage separate.'}
out.write_text(json.dumps(result,separators=(',',':'))+'\n');print(result['validation'])
