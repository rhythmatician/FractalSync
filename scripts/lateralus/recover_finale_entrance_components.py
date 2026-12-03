"""Recover the retimed finale entrance from original sawtooth components.

Usage: python recover_finale_entrance_components.py SCORE BANDS3 BANDS5 FINALE BEFORE OUTPUT
The original one-second advance reads future studio samples, so this is
noncausal evidence. The source clock is interpolated exactly as the edit did.
"""
from pathlib import Path
import hashlib,json,sys
import numpy as np
score_path,b3,b5,finale_path,before_path,out=map(Path,sys.argv[1:])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8'))
score=load(score_path);frames=np.asarray(score['frames'],dtype=float);before=load(before_path);old=np.asarray(before['frames'],dtype=float);b=np.loadtxt(b3);b5v=np.loadtxt(b5);f=load(finale_path)['finale'];samples=f['frames']
if score['fps']!=60 or before['fps']!=60 or len(samples)!=721 or len(b)!=len(frames) or len(b5v)!=len(frames) or np.max(abs(b[:,:3]-b5v[:,:3]))>1e-12:raise ValueError('Clock or source mismatch')
t=np.arange(len(frames))/60;source=np.arange(440*60,444*60+2);age=t[source]-439;position=((age/f['cycle_seconds']+.575)/3%1)*720;j=np.minimum(position.astype(int),719);frac=position-j;anchors=np.asarray([s['anchor'] for s in samples]);seeds=np.asarray([s['seed'] for s in samples]);anchor=anchors[j]+(anchors[j+1]-anchors[j])*frac[:,None];seed=seeds[j]+(seeds[j+1]-seeds[j])*frac[:,None];drift=seeds[-1]-seeds[0];authored=anchor-drift*position[:,None]/720+drift*np.clip(age/49.71,0,1)[:,None];cyan=seed-anchor;source_error=float(np.max(abs(authored+cyan-old[source,:2])))
if source_error>2e-12:raise ValueError(f'Source components mismatch {source_error}')
first,last=439*60,443*60;at=t[first:last];smooth=lambda x:(u:=np.clip(x,0,1))**3*(10-15*u+6*u*u);shift=smooth((at-437)/1)*(1-smooth((at-440)/1));sample=at+shift;terms={name:np.interp(sample,t[source],v[:,0])+1j*np.interp(sample,t[source],v[:,1]) for name,v in [('anchor',authored),('cyan',cyan)]};actual=frames[first:last,0]+1j*frames[first:last,1];error=float(np.max(abs(sum(terms.values())-actual)))
if error>2e-12:raise ValueError(f'Approved score mismatch {error}')
labels={'anchor':('Retimed finale anchor','Original fixed-clock navigation after noncausal source-clock advance.'),'cyan':('Retimed scale sawtooth','Original fixed-clock scale-direction sawtooth after noncausal source-clock advance; not bass detection.')};signals=[]
for name,value in terms.items():
 for axis,part in [('re',value.real),('im',value.imag)]:signals.append({'id':f'{name}_{axis}','label':labels[name][0],'source':labels[name][1],'units':'complex c','values':part.tolist()})
signals.append({'id':'source_clock_shift','label':'Source clock shift','source':'Original entrance advance; positive values use future studio samples.','units':'seconds','values':shift.tolist()})
result={'reference_sha256':sha(score_path),'bands_sha256':sha(b3),'source_bands_sha256':sha(b5),'historical_snapshot_sha256':sha(before_path),'finale_sha256':sha(finale_path),'sample_rate_hz':60,'start_seconds':first/60,'end_seconds':last/60,'max_reference_error':error,'max_source_error':source_error,'signals':signals};out.write_text(json.dumps(result,separators=(',',':'))+'\n',encoding='utf-8');print(f'{last-first} frames; source error {source_error:.3g}; approved score error {error:.3g}')
