"""Recover intro and chorus seed counterfactuals with coupled interaction.

Usage: python recover_opening_components.py SCORE BANDS3 BANDS5 REPLAY_DIR OUTPUT_OPENING OUTPUT_CHORUS2
Run FRACTALSYNC_OPENING_TRACE inspection modes of the original generator.
The baseline may contain other audio and these are not independent gains.
"""
from pathlib import Path
import hashlib,json,math,sys
import numpy as np
score_path,bands_path,bands5_path,root,out1,out2=map(Path,sys.argv[1:])
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
score=load(score_path);frames=np.asarray(score['frames'],dtype=float);bands=np.loadtxt(bands_path);bands5=np.loadtxt(bands5_path)
if score['fps']!=60 or len(bands)!=len(frames) or len(bands5)!=len(frames) or np.max(abs(bands[:,:3]-bands5[:,:3]))>1e-12:raise ValueError('Clock or bands mismatch')
names=['default','base','radial','cyan','cymbal'];paths={n:root/f'opening-recovery-{n}.json' for n in names};replays={n:np.asarray(load(paths[n])['frames'],dtype=float) for n in names}
if any(len(a)!=len(frames) for a in replays.values()):raise ValueError('Replay clock mismatch')
labels={'timed_anchor':('Timed orbit and shore baseline','Original timed orbit and shore geometry with audited radial, cyan and cymbal inputs off; cue timing follows detected audio crash. Chorus 2 retains audio-dependent outgoing motion during its first 0.7 s.'),'radial':('Low-band radial counterfactual','Low-band radius/shore response alone; Chorus 2 geometry is nonlinear in this input.'),'cyan':('Low-band cyan counterfactual','Low-band cyan heading response alone with radial contribution disabled.'),'cymbal':('Cymbal counterfactual','Hi-hat/high-band chorus entrance kick-out with other audited terms disabled.'),'interaction':('Coupled interaction','Actual result minus individual counterfactuals; includes heading and radial interaction.')}
for start,end,out in [(0.,98.85,out1),(231.02,247.93,out2)]:
 first,last=math.ceil(start*60-1e-9),math.ceil(end*60-1e-9);base=replays['base'][first:last,0]+1j*replays['base'][first:last,1];actual=replays['default'][first:last,0]+1j*replays['default'][first:last,1];terms={'timed_anchor':base}
 for name in ['radial','cyan','cymbal']:
  a=replays[name][first:last];terms[name]=a[:,0]+1j*a[:,1]-base
 terms['interaction']=actual-sum(terms.values());expected=frames[first:last,0]+1j*frames[first:last,1];error=float(np.max(abs(actual-expected)))
 if error>2e-12:raise ValueError(f'Generator does not match approved score: {error}')
 signals=[]
 for name,value in terms.items():
  for axis,part in [('re',value.real),('im',value.imag)]:signals.append({'id':f'{name}_{axis}','label':labels[name][0],'source':labels[name][1],'units':'complex c','values':part.tolist()})
 result={'reference_sha256':sha(score_path),'bands_sha256':sha(bands_path),'source_bands_sha256':sha(bands5_path),'historical_replay_sha256':{name:sha(p) for name,p in paths.items()},'sample_rate_hz':60,'start_seconds':first/60,'end_seconds':last/60,'max_reference_error':error,'signals':signals}
 out.write_text(json.dumps(result,separators=(',',':'))+'\n',encoding='utf-8');print(f'{out}: {last-first} frames; max score error {error:.3g}; max interaction {np.max(abs(terms["interaction"])):.3g}')
