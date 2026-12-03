"""Verify Solo1 zoom hold and original fully open rotation gate."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.interpolate import BPoly
ROOT=Path(__file__).resolve().parents[2];D=ROOT/'docs/research/lateralus';raw=(D/'chorus2-solo-camera.json').read_bytes();src=json.loads(raw);generator=Path(sys.argv[1]).read_bytes();g=np.asarray(json.loads(generator)['frames']);score_raw=(D/'choreography-snapshot.json').read_bytes();score=np.asarray(json.loads(score_raw)['frames'])
if hashlib.sha256(score_raw).hexdigest()!=src['reference_sha256'] or hashlib.sha256(generator).hexdigest()!=src['generator_sha256']:raise ValueError('source mismatch')
first,last=15005,16302;start,end=first/60,last/60;i=np.arange(first,last+1);t=i/60;zoom=3.4;error=float(np.max(abs(score[i,4]-zoom)));gate_error=float(np.max(abs(g[i,4]-zoom)));center_error=float(np.max(abs(score[i,2:4])))
if max(error,gate_error,center_error)>1e-12:raise ValueError(f'hold mismatch {error} {gate_error} {center_error}')
mid=(start+end)/2;node=4.0;curve=BPoly.from_derivatives([start,mid,end],[[0.,0.,0.],[np.log(node/zoom),0.,0.],[0.,0.,0.]])
result={'version':1,'reference_sha256':src['reference_sha256'],'source_sha256':hashlib.sha256(raw).hexdigest(),'generator_sha256':hashlib.sha256(generator).hexdigest(),'fps':60,'first_frame':first,'end_frame_inclusive':last,'start_seconds':start,'end_seconds':end,'reference_zoom':zoom,'minimum_zoom':2.75,'probe_time':mid,'probe_value':node,'probe_zoom':(zoom*np.exp(curve(t))).tolist(),'validation':{'approved_zoom_max_error':error,'generator_gate_max_error':gate_error,'center_max_error':center_error},'limitations':'Interior nodes are new authoring controls. Minimum zoom 2.75 preserves the original fully-open rotation gate; frozen footage separate.'}
(D/'solo1-zoom-curve.json').write_text(json.dumps(result,separators=(',',':'))+'\n');print('source samples',len(i),'zoom',error,'gate',gate_error,'center',center_error)
