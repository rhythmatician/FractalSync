"""Verify original Solo2 zoom hold and C2 log-zoom node probe."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.interpolate import BPoly
ROOT=Path(__file__).resolve().parents[2];D=ROOT/'docs/research/lateralus';raw=(D/'human-solo-camera.json').read_bytes();src=json.loads(raw);gate_raw=(D/'swing-long-rotation-inputs.json').read_bytes();gate=json.loads(gate_raw);score_raw=(D/'choreography-snapshot.json').read_bytes();score=np.asarray(json.loads(score_raw)['frames'])
if len({hashlib.sha256(score_raw).hexdigest(),src['reference_sha256'],gate['reference_sha256']})!=1:raise ValueError('score mismatch')
h=src['solo_hold'];start,end=h['start'],h['end'];first,last=round(start*60),round(end*60);i=np.arange(first,last+1);time=i/60;reference=h['zoom'];error=float(np.max(abs(score[i,4]-reference)));g=np.asarray(gate['gate_zoom'])[i-gate['first_frame']];gate_error=float(np.max(abs(g-reference)))
if max(error,gate_error)>1e-12:raise ValueError(f'original zoom/gate mismatch {error} {gate_error}')
mid=(start+end)/2;probe=4.2;curve=BPoly.from_derivatives([start,mid,end],[[0.,0.,0.],[np.log(probe/reference),0.,0.],[0.,0.,0.]])
result={'version':1,'reference_sha256':hashlib.sha256(score_raw).hexdigest(),'source_sha256':hashlib.sha256(raw).hexdigest(),'gate_sha256':hashlib.sha256(gate_raw).hexdigest(),'fps':60,'first_frame':first,'end_frame_inclusive':last,'start_seconds':start,'end_seconds':end,'reference_zoom':reference,'minimum_zoom':2.75,'probe_time':mid,'probe_value':probe,'probe_zoom':(reference*np.exp(curve(time))).tolist(),'validation':{'approved_zoom_max_error':error,'generator_gate_max_error':gate_error,'source':'Original Solo2 constant camera and fully open rotation gate.'},'limitations':'Interior nodes are new authoring controls. Require zoom at or above 2.75x to preserve source rotation gate; studio score and frozen footage separate.'}
(D/'solo2-zoom-curve.json').write_text(json.dumps(result,separators=(',',':'))+'\n');print('source samples',len(i),'zoom error',error,'gate error',gate_error)
