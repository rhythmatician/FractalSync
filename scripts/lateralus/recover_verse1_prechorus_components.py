"""Recover early-verse c counterfactuals and their coupled interaction.

Usage: python recover_verse1_prechorus_components.py SCORE BANDS3 BANDS5 REPLAY_DIR OUTPUT1 OUTPUT2
Replays are generated from FRACTALSYNC_VERSE1_TRACE modes. `recorded_remainder`
includes non-lobe paths and potentially audio; source terms are counterfactual
changes from disabling articulation and other lobe signals, not standalone
independent knobs. The signed interaction is required for exact reconstruction.
"""
from pathlib import Path
import hashlib,json,math,sys
import numpy as np
score_path,bands_path,bands5_path,root,out1,out2=map(Path,sys.argv[1:])
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
score=load(score_path);frames=np.asarray(score['frames'],dtype=float);bands=np.loadtxt(bands_path);bands5=np.loadtxt(bands5_path)
if score['fps']!=60 or len(bands)!=len(frames) or len(bands5)!=len(frames) or np.max(abs(bands[:,:3]-bands5[:,:3]))>1e-12:raise ValueError('Clock or bands mismatch')
names=['default','base','cyan','magenta','articulation','bass','rest'];paths={n:root/f'verse-detail-recovery-{n}.json' for n in names};replays={n:np.asarray(load(paths[n])['frames'],dtype=float) for n in names}
if any(len(a)!=len(frames) for a in replays.values()):raise ValueError('Replay clock mismatch')
labels={'recorded_remainder':('Recorded mixed baseline','Original route with audited lobe, rest-bend and release inputs off; can include previous-scene audio at entry.'),'cyan':('Low RMS cyan counterfactual','Difference with cyan enabled alone; geometry and path blends retained, articulation off.'),'magenta':('High RMS magenta counterfactual','Difference with magenta enabled alone; geometry and path blends retained, articulation off.'),'articulation':('Lobe articulation counterfactual','Difference with hi-hat (pre-chorus 1) or low-band (pre-chorus 2) articulation enabled alone.'),'bass':('Connected lead-in low-band response','Low-band input to the nonlinear cardioid release geometry with other audited terms off.'),'rest':('Audio-shaped rest bend','Full timed rest bend including its mid-band-dependent orientation.'),'interaction':('Coupled lobe interaction','Actual result minus independent counterfactuals; captures coupling through lobe extent and blends.')}
for start,end,out in [(98.85,152.66,out1),(203.55,231.02,out2)]:
 first,last=math.ceil(start*60-1e-9),math.ceil(end*60-1e-9);base=replays['base'][first:last,0]+1j*replays['base'][first:last,1];actual=replays['default'][first:last,0]+1j*replays['default'][first:last,1];terms={'recorded_remainder':base}
 for mode in ['cyan','magenta','articulation','bass','rest']:
  a=replays[mode][first:last];terms[mode]=a[:,0]+1j*a[:,1]-base
 terms['interaction']=actual-sum(terms.values());expected=frames[first:last,0]+1j*frames[first:last,1];error=float(np.max(abs(actual-expected)))
 if error>2e-12:raise ValueError(f'Generator does not match approved score: {error}')
 signals=[]
 for name,value in terms.items():
  source=labels[name][1]
  if name=='bass' and start==203.55:
   source='Historical cardioid release indexes smoothed low RMS by lyric-row index rather than frame; the indexed studio value is zero, so this contribution is zero.'
  for axis,part in [('re',value.real),('im',value.imag)]:signals.append({'id':f'{name}_{axis}','label':labels[name][0],'source':source,'units':'complex c','values':part.tolist()})
 result={'reference_sha256':sha(score_path),'bands_sha256':sha(bands_path),'source_bands_sha256':sha(bands5_path),'historical_replay_sha256':{name:sha(path) for name,path in paths.items()},'sample_rate_hz':60,'start_seconds':first/60,'end_seconds':last/60,'max_reference_error':error,'signals':signals}
 out.write_text(json.dumps(result,separators=(',',':'))+'\n',encoding='utf-8');print(f'{out}: {last-first} frames; max score error {error:.3g}; max interaction {np.max(abs(terms["interaction"])):.3g}')
