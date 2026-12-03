"""Verify source quintic and sample a C2 interior-node edit with SciPy."""
import json,hashlib
from pathlib import Path
import numpy as np
from scipy.interpolate import BPoly
ROOT=Path(__file__).resolve().parents[2];D=ROOT/'docs/research/lateralus'
raw=(D/'swing-seed-spline.json').read_bytes();d=json.loads(raw);score_raw=(D/'choreography-snapshot.json').read_bytes();score=np.asarray(json.loads(score_raw)['frames'])
if hashlib.sha256(score_raw).hexdigest()!=d['reference_sha256']:raise ValueError('score mismatch')
a=np.asarray(d['start']);b=np.asarray(d['end']);t0=d['start_seconds'];t1=d['end_seconds'];h=t1-t0
def state(t):
 u=np.clip((t-t0)/h,0,1);q=u**3*(10+u*(-15+6*u));v=30*u*u*(1-u)**2/h;acc=60*u*(1-u)*(1-2*u)/(h*h);return a+(b-a)*q,(b-a)*v,(b-a)*acc
i=np.arange(d['first_frame'],d['first_frame']+d['frame_count']);time=i/d['fps'];v0,v1,v2=state(time[:,None]);expected=score[i,:2];error=float(np.max(abs(v0-expected)))
if error>1e-12:raise ValueError(f'source mismatch {error}')
mid=(t0+t1)/2;nodes=[];probes=[]
for axis in range(2):
 derivatives=[]
 for t in [t0,mid,t1]:
  x,v,acc=state(t);derivatives.append([float(x[axis]),float(v[axis]),float(acc[axis])])
 derivatives[1][0]+=[.02,-.01][axis];curve=BPoly.from_derivatives([t0,mid,t1],derivatives);probes.append(curve(time))
node,_,_=state(mid);result={'version':1,'reference_sha256':hashlib.sha256(score_raw).hexdigest(),'source_sha256':hashlib.sha256(raw).hexdigest(),'fps':d['fps'],'first_frame':d['first_frame'],'end_frame_exclusive':d['first_frame']+d['frame_count'],'start_seconds':t0,'end_seconds':t1,'reference_start':a.tolist(),'reference_end':b.tolist(),'probe_time':mid,'probe_value':(node+np.array([.02,-.01])).tolist(),'probe_seed':np.stack(probes,axis=1).tolist(),'verification':{'approved_seed_max_error':error},'limitations':'C2 interior node edits are new authoring controls on recovered source, not an original recorded node. Studio path and frozen insert are separate.'}
out=D/'swing-seed-nodes.json';out.write_text(json.dumps(result,separators=(',',':'))+'\n');print('source frames',len(i),'max error',error)
