"""Recover the original Solo2 camera's analytic rotation hold."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.interpolate import BPoly
ROOT=Path(__file__).resolve().parents[2];D=ROOT/'docs/research/lateralus';raw=(D/'human-solo-camera.json').read_bytes();src=json.loads(raw);score_raw=(D/'choreography-snapshot.json').read_bytes();score=np.asarray(json.loads(score_raw)['frames'])
if hashlib.sha256(score_raw).hexdigest()!=src['reference_sha256']:raise ValueError('score mismatch')
h=src['solo_hold'];start,end=h['start'],h['end'];first,last=round(start*60),round(end*60);i=np.arange(first,last+1);t=i/60
base=lambda t:h['rotation_state_at_start']+h['linear_rate']*(t-start)+h['wave_amplitude']*(np.sin(2*np.pi*(t-h['age_origin'])/h['wave_period'])-np.sin(2*np.pi*(start-h['age_origin'])/h['wave_period']))
pred=base(t);error=float(np.max(abs(pred-score[i,9])))
if error>1e-11:raise ValueError(f'original rotation mismatch {error}')
mid=(start+end)/2;curve=BPoly.from_derivatives([start,mid,end],[[0.,0.,0.],[.1,0.,0.],[0.,0.,0.]])
result={'version':1,'reference_sha256':hashlib.sha256(score_raw).hexdigest(),'source_sha256':hashlib.sha256(raw).hexdigest(),'fps':60,'first_frame':first,'end_frame_inclusive':last,'start_seconds':start,'end_seconds':end,'state_at_start':h['rotation_state_at_start'],'rate':h['linear_rate'],'amplitude':h['wave_amplitude'],'period':h['wave_period'],'age_origin':h['age_origin'],'reference_start':float(base(start)),'reference_end':float(base(end)),'probe_time':mid,'probe_value':float(base(mid)+.1),'probe_rotation':(pred+curve(t)).tolist(),'validation':{'approved_rotation_max_error':error,'source':'Original generator linear and sinusoidal camera rotation, gated state captured at entrance.'},'limitations':'Interior nodes are new authoring controls, not historical nodes; recorded source, competing rotation edits and frozen footage separate.'}
(D/'solo2-rotation-curve.json').write_text(json.dumps(result,separators=(',',':'))+'\n');print('source samples',len(i),'max error',error)
