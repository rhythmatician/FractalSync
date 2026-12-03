"""Derive Solo2 accelerating phase polynomial from its discrete trapezoid."""
import hashlib,json
from pathlib import Path
import numpy as np
import sympy as sp
from scipy.interpolate import BPoly
ROOT=Path(__file__).resolve().parents[2];D=ROOT/'docs/research/lateralus';source=(D/'solo2-phase-components.json').read_bytes();d=json.loads(source);score_raw=(D/'choreography-snapshot.json').read_bytes();score=np.asarray(json.loads(score_raw)['frames'])
if hashlib.sha256(score_raw).hexdigest()!=d['reference_sha256']:raise ValueError('score mismatch')
# Sum the exact original sampled seventh-degree rate, including trapezoid endpoints.
N=1971;n,k,u=sp.symbols('n k u');E=lambda x:35*x**4-84*x**5+70*x**6-20*x**7
integral=sp.Poly(sp.expand((sp.summation(E(k/N),(k,1,n-1))+E(n/N)/2).subs(n,N*u)),u)
amp=d['automation']['amplitude'];coeff=[float(integral.nth(i))*amp/60 for i in range(9)];coeff[0]+=d['generator_phase'][0];coeff[1]+=.003*N/60
start,end=406.5,438.15;idx=np.arange(round(start*60),round(end*60)+1);time=idx/60;norm=(time-405.3)/32.85;source_phase=np.polynomial.polynomial.polyval(norm,coeff);observed=score[idx,5];error=float(np.max(abs(source_phase-observed)))
if error>1e-11:raise ValueError(f'original phase mismatch {error}')
mid=(start+end)/2;baseline=lambda t:float(np.polynomial.polynomial.polyval((t-405.3)/32.85,coeff));edit=BPoly.from_derivatives([start,mid,end],[[0.,0.,0.],[.2,0.,0.],[0.,0.,0.]])
result={'version':1,'reference_sha256':hashlib.sha256(score_raw).hexdigest(),'source_sha256':hashlib.sha256(source).hexdigest(),'fps':60,'first_frame':idx[0].item(),'end_frame_inclusive':idx[-1].item(),'start_seconds':start,'end_seconds':end,'source_origin_seconds':405.3,'source_span_seconds':32.85,'power_coefficients':coeff,'reference_start':baseline(start),'reference_end':baseline(end),'probe_time':mid,'probe_value':baseline(mid)+.2,'probe_phase':(source_phase+edit(time)).tolist(),'validation':{'approved_phase_max_error':error,'source':'exact symbolic trapezoidal sum, not a fitted polynomial'},'limitations':'Interior nodes are new authoring controls. Recorded studio baseline/future endpoint estimate; fixed endpoints preserve neighbors. Frozen offline insert remains separate.'}
(D/'solo2-phase-polynomial.json').write_text(json.dumps(result,separators=(',',':'))+'\n');print('phase samples',len(idx),'max error',error)
