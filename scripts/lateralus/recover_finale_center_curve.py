"""Verify the Human release through finale wind camera center hold."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.interpolate import BPoly
D=Path(__file__).resolve().parents[2]/'docs/research/lateralus';raw=(D/'constant-camera-centers.json').read_bytes(); src=json.loads(raw);sraw=(D/'choreography-snapshot.json').read_bytes(); score=np.asarray(json.loads(sraw)['frames']); sha=lambda x:hashlib.sha256(x).hexdigest()
if sha(sraw)!=src['reference_sha256']:raise ValueError('score mismatch')
first,last=24138,28992; start,end=first/60,last/60; t=np.arange(first,last+1)/60
err=float(np.max(abs(score[first:last+1,2:4])))
if err!=0 or src['spans'][2]['first_frame']!=first or src['spans'][2]['end_frame_exclusive']!=last+1:raise ValueError('center or boundary mismatch')
mid=(start+end)/2; target=[.025,-.0125]; w=BPoly.from_derivatives([start,mid,end],[[0.,0.,0.],[1.,0.,0.],[0.,0.,0.]])(t)
out={'version':1,'reference_sha256':src['reference_sha256'],'source_sha256':sha(raw),'fps':60,'first_frame':first,'end_frame_inclusive':last,'start_seconds':start,'end_seconds':end,'reference_center':[0.,0.],'probe_time':mid,'probe_value':target,'probe_weight':w.tolist(),'validation':{'center_max_error':err},'limitations':'Studio score; fixed zero endpoints protect tracking handoffs. Competing center changes conflict. Frozen deep zoom is separate.'}
(D/'finale-center-curve.json').write_text(json.dumps(out,separators=(',',':'))+'\n');print(len(t),err)
