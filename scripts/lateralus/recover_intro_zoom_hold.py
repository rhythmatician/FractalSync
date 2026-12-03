"""Verify the original intro constant zoom and fixed-camera interval."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.interpolate import BPoly
ROOT=Path(__file__).resolve().parents[2];D=ROOT/'docs/research/lateralus';raw=(D/'opening-camera-components.json').read_bytes();src=json.loads(raw);score_raw=(D/'choreography-snapshot.json').read_bytes();score=np.asarray(json.loads(score_raw)['frames'])
if hashlib.sha256(score_raw).hexdigest()!=src['reference_sha256']:raise ValueError('score mismatch')
first,last=1800,4388;start,end=first/60,last/60;i=np.arange(first,last+1);t=i/60;zoom=.82;error=float(np.max(abs(score[i,4]-zoom)));rot=float(np.max(abs(score[i,9])))
if max(error,rot)>1e-12:raise ValueError(f'hold mismatch {error} {rot}')
mid=(start+end)/2;node=1.0;curve=BPoly.from_derivatives([start,mid,end],[[0.,0.,0.],[np.log(node/zoom),0.,0.],[0.,0.,0.]])
result={'version':1,'reference_sha256':hashlib.sha256(score_raw).hexdigest(),'source_sha256':hashlib.sha256(raw).hexdigest(),'fps':60,'first_frame':first,'end_frame_inclusive':last,'start_seconds':start,'end_seconds':end,'reference_zoom':zoom,'minimum_zoom':.01,'probe_time':mid,'probe_value':node,'probe_zoom':(zoom*np.exp(curve(t))).tolist(),'validation':{'approved_zoom_max_error':error,'max_rotation':rot,'source':'Original intro settled hold before guitar swell.'},'limitations':'Interior nodes are new authoring controls. Camera rotation must stay zero; recorded audio and subsequent swell separate.'}
(D/'intro-zoom-hold-curve.json').write_text(json.dumps(result,separators=(',',':'))+'\n');print('source samples',len(i),'zoom error',error,'rotation max',rot)
