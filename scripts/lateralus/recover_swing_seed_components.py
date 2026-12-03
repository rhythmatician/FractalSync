"""Recover Swing c terms after the six-second entrance and its tame fade.

Usage: python recover_swing_seed_components.py SCORE BANDS3 BANDS5 REPLAY_DIR OUTPUT
Inputs include swing-recovery modes and the historical pre-tame snapshot.
"""
from pathlib import Path
import hashlib,json,sys
import numpy as np
score_path,bands_path,bands5_path,root,out=map(Path,sys.argv[1:])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8'))
score=load(score_path);frames=np.asarray(score['frames'],dtype=float);bands=np.loadtxt(bands_path);bands5=np.loadtxt(bands5_path)
if score['fps']!=60 or len(bands)!=len(frames) or len(bands5)!=len(frames) or np.max(abs(bands[:,:3]-bands5[:,:3]))>1e-12:raise ValueError('Clock or bands mismatch')
names=['default','anchor','cyan','cartesian'];paths={n:root/f'swing-recovery-{n}.json' for n in names};replays={n:np.asarray(load(paths[n])['frames'],dtype=float) for n in names};snapshot=root/'lateralus-before-spiral-tame.json';before=np.asarray(load(snapshot)['frames'],dtype=float)
first,last=377*60,399*60;times=np.arange(first,last)/60
terms={name:replays[name][first:last,0]+1j*replays[name][first:last,1] for name in ['anchor','cyan','cartesian']};default=replays['default'][first:last,0]+1j*replays['default'][first:last,1]; prior=before[first:last,0]+1j*before[first:last,1];error0=float(np.max(abs(sum(terms.values())-default)));error1=float(np.max(abs(default-prior)))
if max(error0,error1)>2e-12:raise ValueError(f'Generator or pre-tame mismatch: {error0}, {error1}')
u=np.clip((times-381)/14,0,1);w=u**4*(35-84*u+70*u*u-20*u**3);fixed=-.745-.113j;terms['anchor']=terms['anchor']*(1-w)+fixed*w
for name in ['cyan','cartesian']:terms[name]*=1-w
actual=frames[first:last,0]+1j*frames[first:last,1];error=float(np.max(abs(sum(terms.values())-actual)))
if error>2e-12:raise ValueError(f'Approved score mismatch {error}')
labels={'anchor':('Spiral anchor','Fixed spiral anchor after original tame fade.'),'cyan':('Low-band cyan response','Original zoom-scaled low-band response with historical tame fade.'),'cartesian':('Early Cartesian audio response','Original low/high Cartesian term with original 5s fade and tame fade; zero in this interval.')}
signals=[]
for name,value in terms.items():
 for axis,part in [('re',value.real),('im',value.imag)]:signals.append({'id':f'{name}_{axis}','label':labels[name][0],'source':labels[name][1],'units':'complex c','values':part.tolist()})
result={'reference_sha256':sha(score_path),'bands_sha256':sha(bands_path),'source_bands_sha256':sha(bands5_path),'historical_replay_sha256':{name:sha(p) for name,p in paths.items()},'historical_snapshot_sha256':sha(snapshot),'sample_rate_hz':60,'start_seconds':first/60,'end_seconds':last/60,'max_reference_error':error,'max_generator_term_error':error0,'signals':signals}
out.write_text(json.dumps(result,separators=(',',':'))+'\n',encoding='utf-8');print(f'{last-first} frames; generator term error {error0:.3g}; approved score error {error:.3g}')
