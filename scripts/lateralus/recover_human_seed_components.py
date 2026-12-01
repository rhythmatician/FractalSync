"""Recover the held-Human seed curve and preserve the unresolved fill.

Usage: python recover_human_seed_components.py SCORE BANDS3 BANDS5 BEFORE OUTPUT
The Hermite endpoint derivatives come from future recorded frames. The fill
remains a recorded, unseparated remainder; no audio source is invented.
"""
from pathlib import Path
import hashlib,json,sys
import numpy as np
from scipy.interpolate import BPoly
score_path,bands_path,bands5_path,before_path,out=map(Path,sys.argv[1:])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8'))
score=load(score_path);before=load(before_path);frames=np.asarray(score['frames'],dtype=float);prior=np.asarray(before['frames'],dtype=float);bands=np.loadtxt(bands_path);bands5=np.loadtxt(bands5_path)
if score['fps']!=60 or before['fps']!=60 or len(frames)!=len(prior) or len(frames)!=len(bands) or len(frames)!=len(bands5) or np.max(abs(bands[:,:3]-bands5[:,:3]))>1e-12:raise ValueError('Clock or bands mismatch')
first,last=399*60,round(405.3*60); times=np.arange(first,last)/60;endpoint=round(400.95*60);indices=np.arange(endpoint-5,endpoint+1);z=prior[indices,0]+1j*prior[indices,1];coef=np.polynomial.polynomial.polyfit((indices-endpoint)/60,z,3);initial=complex(*prior[399*60,:2]);curve=BPoly.from_derivatives([399.2,400.95],[[initial,0j,0j],[z[-1],coef[1],2*coef[2]]]);held=times<400.95;value=np.full(last-first,initial,dtype=complex);after=held&(times>=399.2);value[after]=curve(times[after]);recorded=np.zeros(last-first,dtype=complex);recorded[~held]=prior[first:last,0][~held]+1j*prior[first:last,1][~held];value[~held]=0
actual=frames[first:last,0]+1j*frames[first:last,1];error=float(np.max(abs(value+recorded-actual)))
if error>2e-12:raise ValueError(f'Approved seed mismatch {error}')
signals=[]
for name,part,label,source in [('timed_curve',value,'Held vocal seed interpolation','Original Hermite curve; endpoint velocity and acceleration estimated from future saved frames.'),('recorded_remainder',recorded,'Unseparated fill seed','Original saved fill, possibly audio-driven; not yet decomposed.')]:
 for axis,data in [('re',part.real),('im',part.imag)]:signals.append({'id':f'{name}_{axis}','label':label,'source':source,'units':'complex c','values':data.tolist()})
result={'reference_sha256':sha(score_path),'bands_sha256':sha(bands_path),'source_bands_sha256':sha(bands5_path),'historical_snapshot_sha256':sha(before_path),'sample_rate_hz':60,'start_seconds':first/60,'end_seconds':last/60,'max_reference_error':error,'signals':signals}
out.write_text(json.dumps(result,separators=(',',':'))+'\n',encoding='utf-8');print(f'{last-first} frames; score error {error:.3g}; fill intentionally unseparated')
