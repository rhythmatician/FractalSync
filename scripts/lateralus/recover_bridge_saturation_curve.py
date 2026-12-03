"""Verify the bridge stored saturation hold and export a C2 probe."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.interpolate import BPoly
D=Path(__file__).resolve().parents[2]/'docs/research/lateralus';raw=(D/'constant-saturation.json').read_bytes();src=json.loads(raw);sraw=(D/'choreography-snapshot.json').read_bytes();score=np.asarray(json.loads(sraw)['frames']);sha=lambda x:hashlib.sha256(x).hexdigest()
if sha(sraw)!=src['reference_sha256']:raise ValueError('score mismatch')
first,last=17343,22320;start,end=first/60,last/60;t=np.arange(first,last+1)/60;value=src['spans'][4]['value'];err=float(np.max(abs(score[first:last+1,6]-value)))
if err!=0 or src['spans'][4]['first_frame']!=first or src['spans'][4]['end_frame_exclusive']!=last+1:raise ValueError('saturation hold mismatch')
mid=(start+end)/2;target=.9;w=BPoly.from_derivatives([start,mid,end],[[0.,0.,0.],[target-value,0.,0.],[0.,0.,0.]])(t)
out={'version':1,'reference_sha256':src['reference_sha256'],'source_sha256':sha(raw),'fps':60,'first_frame':first,'end_frame_inclusive':last,'start_seconds':start,'end_seconds':end,'reference_saturation':value,'probe_time':mid,'probe_value':target,'probe_saturation':(value+w).tolist(),'validation':{'saturation_max_error':err},'limitations':'Studio stored saturation; source-relative deviations compose additively with other saturation operations and require output 0–1. Shader presentation and offline insert separate.'}
(D/'bridge-saturation-curve.json').write_text(json.dumps(out,separators=(',',':'))+'\n');print(len(t),err)
