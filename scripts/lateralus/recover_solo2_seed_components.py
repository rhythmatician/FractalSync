"""Recover pre-pitstop Guitar solo 2 seed terms from verified Rust replays.

Usage: python recover_solo2_seed_components.py SCORE BANDS3 BANDS5 REPLAY_DIR OUTPUT
Base includes the original incoming fill. Cyan/magenta/radial are differences
from that baseline and are carried through the true entry blend.
"""
from pathlib import Path
import hashlib,json,sys
import numpy as np
score_path,bands_path,bands5_path,root,out=map(Path,sys.argv[1:])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8'))
score=load(score_path);frames=np.asarray(score['frames'],dtype=float);bands=np.loadtxt(bands_path);bands5=np.loadtxt(bands5_path)
if score['fps']!=60 or len(bands)!=len(frames) or len(bands5)!=len(frames) or np.max(abs(bands[:,:3]-bands5[:,:3]))>1e-12:raise ValueError('Clock or bands mismatch')
names=['default','base','cyan','magenta','radial'];paths={n:root/f'solo2-recovery-{n}.json' for n in names};replays={n:np.asarray(load(paths[n])['frames'],dtype=float) for n in names}
first,last=round(405.3*60),round(432*60);base=replays['base'][first:last,0]+1j*replays['base'][first:last,1];actual=replays['default'][first:last,0]+1j*replays['default'][first:last,1];terms={'recorded_remainder':base}
for name in ['cyan','magenta','radial']:
 a=replays[name][first:last];terms[name]=a[:,0]+1j*a[:,1]-base
error0=float(np.max(abs(sum(terms.values())-actual)));expected=frames[first:last,0]+1j*frames[first:last,1];error=float(np.max(abs(actual-expected)))
if max(error,error0)>2e-12:raise ValueError(f'Replay mismatch {error}, {error0}')
labels={'recorded_remainder':('Mixed baseline','Timed orbit and original incoming fill, which may include audio.'),'cyan':('Low-band cyan','Low-band cyan contribution after original entrance blend.'),'magenta':('High-band magenta','High-band magenta contribution after original entrance blend.'),'radial':('Low-band orbital radius','Low-band orbit-radius contribution, separate from cyan.')}
signals=[]
for name,value in terms.items():
 for axis,part in [('re',value.real),('im',value.imag)]:signals.append({'id':f'{name}_{axis}','label':labels[name][0],'source':labels[name][1],'units':'complex c','values':part.tolist()})
result={'reference_sha256':sha(score_path),'bands_sha256':sha(bands_path),'source_bands_sha256':sha(bands5_path),'historical_replay_sha256':{name:sha(p) for name,p in paths.items()},'sample_rate_hz':60,'start_seconds':first/60,'end_seconds':last/60,'max_reference_error':error,'max_generator_term_error':error0,'signals':signals}
out.write_text(json.dumps(result,separators=(',',':'))+'\n',encoding='utf-8');print(f'{last-first} frames; term error {error0:.3g}; approved score error {error:.3g}')
