"""Recover fixed pinch hold; source inherited angle remains a guarded dependency."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.interpolate import BPoly
D=Path(__file__).resolve().parents[2]/'docs/research/lateralus'
raw=(D/'pinch-camera.json').read_bytes(); src=json.loads(raw)
sraw=(D/'choreography-snapshot.json').read_bytes(); score=np.asarray(json.loads(sraw)['frames'])
if hashlib.sha256(sraw).hexdigest()!=src['reference_sha256']:raise ValueError('score mismatch')
first,last=31249,31620; start,end=first/60,last/60; t=np.arange(first,last+1)/60
angle=src['after_release']['rotation_hold']; err=float(np.max(abs(score[first:last+1,9]-angle)))
if err>1e-12 or np.min(score[first:last+1,4])<2.75 or src['after_release']['alignment_start_seconds']!=end:raise ValueError('hold or gate mismatch')
mid=(start+end)/2; target=angle+.05; shape=BPoly.from_derivatives([start,mid,end],[[0.,0.,0.],[.05,0.,0.],[0.,0.,0.]])
out={'version':1,'reference_sha256':src['reference_sha256'],'source_sha256':hashlib.sha256(raw).hexdigest(),'generator_sha256':src['generator_sha256'],'fps':60,'first_frame':first,'end_frame_inclusive':last,'start_seconds':start,'end_seconds':end,'reference_angle':angle,'minimum_zoom':2.75,'probe_time':mid,'probe_value':target,'probe_rotation':(angle+shape(t)).tolist(),'validation':{'rotation_max_error':err},'limitations':'Inherited angle is source-bound; changed upstream rotation conflicts. Frozen deep zoom is separate.'}
(D/'pinch-rotation-curve.json').write_text(json.dumps(out,separators=(',',':'))+'\n');print(len(t),err)
