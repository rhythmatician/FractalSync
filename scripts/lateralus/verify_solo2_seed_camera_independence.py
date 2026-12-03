"""Check original-generator Solo2 seed and camera counterfactual composition."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];p=Path(sys.argv[1]);out=Path(sys.argv[2])
def get(n):
 raw=(p/n).read_bytes();return raw,np.asarray(json.loads(raw)['frames'])
raw,a=get('audit-mapping-generator.json');cr,c=get('audit-solo2-joint-camera.json');sr,s=get('solo2-gain-all2.json');jr,j=get('audit-solo2-seed-camera.json')
source=(ROOT/'docs/research/lateralus/solo2-joint-source.json').read_bytes();d=json.loads(source)
if hashlib.sha256(raw).hexdigest()!='dba11313a1198f6a128a2df9075bfa2f306b8cdc09db1553daf5cd075c39e4c6':raise ValueError('wrong original generator')
if hashlib.sha256(sr).hexdigest()!=d['probe_sha256']['solo2-gain-all2.json']:raise ValueError('wrong seed-only source')
error=float(np.max(abs(j-c-s+a)));nonseed=float(np.max(abs((s-a)[:,2:])));camera_seed=float(np.max(abs((c-a)[:,:2])))
# Historical finale advance samples future generator frames. Verify that its
# 439-441 output has no changed seed even though it reads the frozen tail.
t=np.arange(len(a))/60.;idx=np.arange(439*60,441*60+1)
def smooth3(x):
 u=np.clip(x,0,1);return u*u*u*(10+u*(-15+6*u))
shift=smooth3(t[idx]-437)*(1-smooth3(t[idx]-440));clock=t[idx]+shift
advanced=np.column_stack([np.interp(clock,t,(s-a)[:,k]) for k in (0,1)])
tail=float(np.max(np.abs(advanced)))
if max(error,nonseed,camera_seed,tail)>1e-12:raise ValueError([error,nonseed,camera_seed,tail])
result={'version':1,'reference_sha256':d['reference_sha256'],'original_generator_sha256':hashlib.sha256(raw).hexdigest(),'seed_only_sha256':hashlib.sha256(sr).hexdigest(),'camera_only_sha256':hashlib.sha256(cr).hexdigest(),'joint_sha256':hashlib.sha256(jr).hexdigest(),'fps':60,'seed_first_frame':d['first_frame'],'seed_end_frame_exclusive':d['end_frame_exclusive'],'max_joint_difference':error,'max_seed_only_nonseed_difference':nonseed,'max_camera_only_seed_difference':camera_seed,'max_advanced_seed_after_439':tail,'scope':'Single studio generator trial: cyan, magenta and radial gains doubled; camera target 3.9 and rotation rate .47. Historical pit-stop transform operates only on seed, with its own verified source replay. Other edits, fixed offline insert and general causal live performance remain separate.'}
out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
