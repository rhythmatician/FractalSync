"""Extract the full-weight fixed spiral seed from verified live-spiral compositing.

Usage: python recover_fixed_spiral_seed.py SCORE LIVE_SPIRAL_EVIDENCE OUTPUT
At full weight the original input cancels exactly; this is a fixed studio track,
not an inferred live audio drive or an independent model.
"""
from pathlib import Path
import hashlib,json,sys
import numpy as np
score_path,evidence_path,out=map(Path,sys.argv[1:])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8'))
score=load(score_path);ev=load(evidence_path);frames=np.asarray(score['frames'],float)
if score['fps']!=60 or ev['sample_rate_hz']!=60 or ev['reference_sha256']!=sha(score_path):raise ValueError('Wrong score/clock')
s={v['id']:np.asarray(v['values']) for v in ev['signals']};first,last=29981,31023;offset=first-round(ev['start_seconds']*60);n=last-first; sl=slice(offset,offset+n)
if not np.all(s['blend_weight'][sl]==1):raise ValueError('Input still contributes at selected frames')
track=s['recorded_remainder_re'][sl]+s['spiral_overlay_re'][sl]+1j*(s['recorded_remainder_im'][sl]+s['spiral_overlay_im'][sl]);actual=frames[first:last,0]+1j*frames[first:last,1];error=float(np.max(abs(track-actual)))
if error>2e-12:raise ValueError(f'Score mismatch {error}')
signals=[{'id':f'spiral_{axis}','label':'Fixed spiral track','source':'Full-weight fixed studio spiral seed; earlier mixed input cancels. Not a live audio route.','units':'complex c','values':v.tolist()} for axis,v in [('re',track.real),('im',track.imag)]]
result={'reference_sha256':sha(score_path),'bands_sha256':ev['bands_sha256'],'source_bands_sha256':ev['source_bands_sha256'],'spiral_evidence_sha256':sha(evidence_path),'sample_rate_hz':60,'start_seconds':first/60,'end_seconds':last/60,'max_reference_error':error,'signals':signals};out.write_text(json.dumps(result,separators=(',',':'))+'\n',encoding='utf-8');print(f'{n} full-weight spiral frames; error {error:.3g}')
