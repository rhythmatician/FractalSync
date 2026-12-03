"""Recover original linear finale phase before the Spiral out transition."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.interpolate import BPoly
ROOT=Path(__file__).resolve().parents[2];D=ROOT/'docs/research/lateralus';raw=(D/'finale-phase-components.json').read_bytes();source=json.loads(raw);score_raw=(D/'choreography-snapshot.json').read_bytes();score=np.asarray(json.loads(score_raw)['frames'])
if hashlib.sha256(score_raw).hexdigest()!=source['reference_sha256']:raise ValueError('score mismatch')
start,end=445.,499.65;first,last=round(start*60),round(end*60);i=np.arange(first,last+1);t=i/60;j=i-source['first_frame'];observed=score[i,5];components=np.asarray(source['generator_phase'])[j]+np.asarray(source['sweep'])[j]
a,b=float(observed[0]),float(observed[-1]);line=a+(b-a)*(t-start)/(end-start);error=float(np.max(abs(line-observed)));component_error=float(np.max(abs(components-observed)))
if max(error,component_error)>1e-11:raise ValueError(f'line/source mismatch {error} {component_error}')
mid=(start+end)/2;curve=BPoly.from_derivatives([start,mid,end],[[0.,0.,0.],[.2,0.,0.],[0.,0.,0.]])
result={'version':1,'reference_sha256':hashlib.sha256(score_raw).hexdigest(),'source_sha256':hashlib.sha256(raw).hexdigest(),'fps':60,'first_frame':first,'end_frame_inclusive':last,'start_seconds':start,'end_seconds':end,'source_origin_seconds':start,'source_span_seconds':end-start,'power_coefficients':[a,b-a,0.,0.,0.,0.,0.,0.,0.],'reference_start':a,'reference_end':b,'probe_time':mid,'probe_value':(a+b)/2+.2,'probe_phase':(line+curve(t)).tolist(),'validation':{'line_max_error':error,'components_max_error':component_error,'source':'Original linear generator phase plus linear middle of original normalized sweep.'},'limitations':'Interior nodes are new authoring controls; audio-driven Spiral out and frozen offline footage remain separate.'}
(D/'finale-phase-line-nodes.json').write_text(json.dumps(result,separators=(',',':'))+'\n');print('source samples',len(i),'max error',error,'component error',component_error)
