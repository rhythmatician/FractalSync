"""Recover original wind seed terms and pass them through live spiral compositing.

Usage: python recover_wind_components.py SCORE SPIRAL_TRACE REPLAY_DIR OUTPUT
REPLAY_DIR must contain wind-recovery-{default,saw,shore,cyan,magenta,settle}.json
from FRACTALSYNC_WIND_TRACE inspection runs of the original Rust generator.
Shore geometry depends nonlinearly on audio; the offline spiral input is not a
live route. Verify output against the approved score before displaying it.
"""
import hashlib,json,sys
from pathlib import Path
import numpy as np
score_path,spiral_path,root,out=map(Path,sys.argv[1:])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8'))
score=load(score_path);spiral=load(spiral_path)
if sha(score_path)!=spiral['reference_sha256'] or score['fps']!=60 or spiral['sample_rate_hz']!=60:raise ValueError('Wrong score or clock')
frames=np.asarray(score['frames'],dtype=float); names=['default','saw','shore','cyan','magenta','settle']; paths={name:root/f'wind-recovery-{name}.json' for name in names}; replays={name:np.asarray(load(paths[name])['frames'],dtype=float) for name in names}
if any(len(value)!=len(frames) for value in replays.values()):raise ValueError('Replay clock mismatch')
first=round(spiral['start_seconds']*60);last=round(499.68*60); n=last-first
signals={item['id']:item['values'] for item in spiral['signals']};alpha=np.asarray(signals['blend_weight'][:n]);overlay=np.asarray(signals['spiral_overlay_re'][:n])+1j*np.asarray(signals['spiral_overlay_im'][:n]);original=np.asarray(signals['recorded_remainder_re'][:n])+1j*np.asarray(signals['recorded_remainder_im'][:n]);
terms={name:replays[name][first:last,0]+1j*replays[name][first:last,1] for name in names if name!='default'}
default=replays['default'][first:last,0]+1j*replays['default'][first:last,1]
term_error=float(np.max(abs(sum(terms.values())-default)));base_error=float(np.max(abs(default-original)))
if max(term_error,base_error)>2e-12:raise ValueError(f'Generator mismatch: {term_error}, {base_error}')
terms={name:value*(1-alpha) for name,value in terms.items()};terms['spiral']=overlay+alpha*original
actual=frames[first:last,0]+1j*frames[first:last,1];error=float(np.max(abs(sum(terms.values())-actual)))
if error>2e-12:raise ValueError(f'Score mismatch: {error}')
labels={'saw':('Timed sawtooth carryover','Sampled authored sawtooth scaled by original wind, settle and spiral blend weights'), 'shore':('Wind shore geometry','Cardioid point depends nonlinearly on mid/high audio, with original blend weights'), 'cyan':('Low-band cyan response','Direction computed at the audio-dependent shore point; smoothed low RMS and original blend weights'), 'magenta':('High-band magenta response','Direction computed at the audio-dependent shore point; smoothed high RMS and original blend weights'), 'settle':('Spiral approach and detour','Timed destination and imaginary detour, with original spiral blend weight'), 'spiral':('Recorded spiral input','Fixed historical offline spiral seed multiplied by its compositing weight')}
components=[]
for name,arr in terms.items():
 for axis,values in [('re',arr.real),('im',arr.imag)]:components.append({'id':f'{name}_{axis}','label':labels[name][0],'source':labels[name][1],'units':'complex c','values':values.tolist()})
result={'reference_sha256':sha(score_path),'bands_sha256':spiral['bands_sha256'],'source_bands_sha256':spiral['source_bands_sha256'],'spiral_evidence_sha256':sha(spiral_path),'historical_replay_sha256':{name:sha(p) for name,p in paths.items()},'sample_rate_hz':60,'start_seconds':first/60,'end_seconds':last/60,'max_reference_error':error,'max_generator_term_error':term_error,'signals':components}
out.write_text(json.dumps(result,separators=(',',':'))+'\n',encoding='utf-8');print(f'{n} frames; generator term error {term_error:.3g}; score error {error:.3g}')
