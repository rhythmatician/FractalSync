"""Capture and validate generator rotation state through the closing entry."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
p=Path(sys.argv[1]);out=Path(sys.argv[2]);ROOT=Path(__file__).resolve().parents[2]
def digest(b):return hashlib.sha256(b).hexdigest()
def csv(name):return np.genfromtxt(p/name,delimiter=',',converters={2:lambda s:float(s in ('true',b'true'))})
def score(name):
 raw=(p/name).read_bytes();return raw,np.asarray(json.loads(raw)['frames'])[:,9]
a=csv('audit-swing-long-default.csv');b=csv('audit-swing-long-edited.csv');c=csv('audit-swing-long-plus.csv')
if a.shape!=(9301,3) or np.max(abs(a[:,1:]-b[:,1:])) or np.max(abs(a[:,1:]-c[:,1:])):raise ValueError('clock/zoom mismatch')
error=float(np.max(abs(b[:,0]+c[:,0]-2*a[:,0])))
if error>1e-12:raise ValueError('desired target is not affine')
raw,r=score('audit-swing-rotation-default.json');r1,s=score('audit-swing-rotation-edited.json');r2,t=score('audit-swing-rotation-plus.json')
if digest(raw)!='dba11313a1198f6a128a2df9075bfa2f306b8cdc09db1553daf5cd075c39e4c6':raise ValueError('wrong original generator')
initial=float(r[372*60-1]);prevz=1.4466492255647614
def run(d):
 state=initial;prev=0.;z0=prevz;vals=[]
 for (v,z,push) in d:
  if push or (z>=2.5 and z0>=2.5):
   x=np.clip((z-2.5)/.25,0,1);g=1. if push else x*x*x*(10+x*(-15+6*x))
   state+=np.clip(v-prev,-.032,.032)*g
  prev=v;z0=z;vals.append(state)
 return np.asarray(vals)
sl=slice(372*60,527*60+1)
errors=[float(np.max(abs(run(x)-y[sl]))) for x,y in ((a,r),(b,s),(c,t))]
if max(errors)>1e-11:
 diff=abs(run(a)-r[sl]);print('first mismatch',372+np.flatnonzero(diff>1e-11)[0]/60,'max at',372+np.argmax(diff)/60);raise ValueError(f'generator recurrence mismatch: {errors}')
result={'version':1,'reference_sha256':digest((ROOT/'docs/research/lateralus/choreography-snapshot.json').read_bytes()),'generator_sha256':digest(raw),'probe_sha256':digest(r1),'fps':60,'first_frame':372*60,'end_frame_exclusive':527*60+1,'initial_rotation':initial,'initial_desired':0.,'initial_zoom':prevz,'desired':a[:,0].tolist(),'target_sensitivity':((c[:,0]-b[:,0])/.2).tolist(),'gate_zoom':a[:,1].tolist(),'vocal_push':a[:,2].astype(bool).tolist(),'probe_rotation':s[sl].tolist(),'probe_target':-1.2,'validation':{'affine_desired_error':error,'generator_recurrence_errors':errors},'limitations':'Studio-specific captured generator state; branch, live spiral geometry, Human retimes, closing and offline constraints require separate replay.'}
out.write_text(json.dumps(result,separators=(',',':'))+'\n');print(result['validation'])
