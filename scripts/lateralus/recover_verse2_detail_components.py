"""Separate Verse 2 audio-shaped rest bend from the original seed evidence.

Usage: python recover_verse2_detail_components.py SCORE OLD_COMPONENTS REPLAY_DIR OUTPUT
Replays use original combined lobe directions; cyan/magenta are unlimited
accounting terms, and limiter correction is the actual bounded result.
"""
from pathlib import Path
import hashlib,json,sys
import numpy as np
score_path,old_path,root,out=map(Path,sys.argv[1:])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8'))
score=load(score_path);old=load(old_path);frames=np.asarray(score['frames'],float)
if old['reference_sha256']!=sha(score_path) or score['fps']!=60:raise ValueError('Wrong reference clock')
names=['default','base','cyan','magenta','rest'];paths={n:root/f'verse2-detail-recovery-{n}.json' for n in names};r={n:np.asarray(load(p)['frames'],float) for n,p in paths.items()}
first=round(old['start_seconds']*60);n=len(old['signals'][0]['values']);last=first+n
z=lambda name:r[name][first:last,0]+1j*r[name][first:last,1]
base=z('base'); cyan=z('cyan')-base; magenta=z('magenta')-base; rest=z('rest')-base;actual=z('default'); limiter=actual-base-cyan-magenta-rest
expected=frames[first:last,0]+1j*frames[first:last,1];error=float(np.max(abs(actual-expected)))
old_signals={x['id']:np.asarray(x['values']) for x in old['signals']};oldbase=old_signals['seed_base_re']+1j*old_signals['seed_base_im'];oldlimit=old_signals['limiter_re']+1j*old_signals['limiter_im'];consistency=max(float(np.max(abs(base+rest-oldbase))),float(np.max(abs(limiter-oldlimit))))
if max(error,consistency)>2e-12:raise ValueError(f'Replay mismatch score {error}, old decomposition {consistency}')
labels={'seed_base':('Base path','Original base with lobe sources and rest bend off; incoming scene can contain audio.'),'cyan':('Cyan request contribution','Unlimited cyan response using the actual combined direction and extent.'),'magenta':('Magenta request contribution','Unlimited magenta response using the actual combined direction and extent.'),'rest':('Audio-shaped rest bend','Full rest bend with its mid-band-dependent orientation, after spatial blends and conjugation.'),'limiter':('Coupled lobe limiter','Actual bounded response minus combined unlimited cyan and magenta responses.')}
signals=[]
for name,value in [('seed_base',base),('cyan',cyan),('magenta',magenta),('rest',rest),('limiter',limiter)]:
 for axis,part in [('re',value.real),('im',value.imag)]:signals.append({'id':f'{name}_{axis}','label':labels[name][0],'source':labels[name][1],'units':'complex c','values':part.tolist()})
for s in old['signals']:
 if s['id'] in ('cyan_request','magenta_request','scene_transition_weight'):signals.append(s)
result={'reference_sha256':sha(score_path),'bands_sha256':old['bands_sha256'],'source_bands_sha256':old['source_bands_sha256'],'original_evidence_sha256':sha(old_path),'historical_replay_sha256':{n:sha(p) for n,p in paths.items()},'sample_rate_hz':60,'start_seconds':first/60,'end_seconds':last/60,'max_reference_error':error,'max_original_consistency_error':consistency,'signals':signals};out.write_text(json.dumps(result,separators=(',',':'))+'\n',encoding='utf-8');print(f'{n} frames; score error {error:.3g}; original decomposition consistency {consistency:.3g}')
