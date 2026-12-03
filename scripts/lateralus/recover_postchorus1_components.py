"""Verify and export the steady Post-chorus 1 Cartesian seed decomposition.

Usage: python recover_postchorus1_components.py SCORE BANDS3 BANDS5 OUTPUT
The preceding retimed crossfade is outside this evidence interval.
"""
import hashlib,json,sys
from pathlib import Path
import numpy as np
score_path,bands_path,bands5_path,out=map(Path,sys.argv[1:])
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
score=json.loads(score_path.read_text(encoding='utf-8'));frames=np.asarray(score['frames'],dtype=float);bands=np.loadtxt(bands_path);bands5=np.loadtxt(bands5_path)
if score['fps']!=60 or len(frames)!=len(bands) or len(bands)!=len(bands5) or np.max(abs(bands[:,:3]-bands5[:,:3]))>1e-12: raise ValueError('clock or band mismatch')
first,last=round(170.8*60),round(178.68*60); times=np.arange(first,last)/60; orbit=np.exp(.8j*(times-168.97));base=-1+.05*orbit;low=.09*bands[first:last,0]*orbit; observed=frames[first:last,0]+1j*frames[first:last,1];error=float(np.max(abs(base+low-observed)))
if error>1e-12: raise ValueError(f'Post-chorus 1 seed mismatch {error}')
signals=[]
for name,part,label in [('seed_base',base,'Timed orbital baseline'),('low_rms',low,'Low-band RMS radial response')]:
 for axis,values in [('re',part.real),('im',part.imag)]:
  signals.append({'id':f'{name}_{axis}','label':label,'source':'Verified original rehearsal generator: c = -1 + (0.05 + 0.09 low RMS) exp(0.8 i (t - 168.97 s))','units':'complex c','values':values.tolist()})
result={'reference_sha256':digest(score_path),'bands_sha256':digest(bands_path),'source_bands_sha256':digest(bands5_path),'sample_rate_hz':60,'start_seconds':first/60,'end_seconds':last/60,'max_reference_error':error,'signals':signals}
out.write_text(json.dumps(result,separators=(',',':'))+'\n',encoding='utf-8');print(f'{last-first} verified frames; max error {error:.3g}')
