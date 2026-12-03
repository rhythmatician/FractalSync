"""Recover live-spiral seed compositing with the original saved inputs.

Usage: python recover_live_spiral_seed.py SCORE BANDS3 BANDS5 HISTORY OUTPUT
The original source includes unseparated motion. This offline special case is
not evidence of a live audio route.
"""
import hashlib,json,os,runpy,sys
from pathlib import Path
import numpy as np
from scipy.interpolate import make_interp_spline
score_path,bands_path,bands5_path,root,output=map(Path,sys.argv[1:])
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
score=json.loads(score_path.read_text(encoding='utf-8')); frames=np.asarray(score['frames'],dtype=float)
base_path=root/'lateralus-rehearsal-camera-bridge-verified.json'; base_score=json.loads(base_path.read_text(encoding='utf-8')); base_frames=np.asarray(base_score['frames'],dtype=float)
if score['fps']!=60 or base_score['fps']!=60 or len(frames)!=len(base_frames):raise ValueError('clock mismatch')
source=root/'render-inner-eye-smooth-ride.py'
# The historical script resolves `tmp/live-setlist` relative to its repository.
previous_cwd=Path.cwd()
try:
 os.chdir(root.parent.parent)
 track=runpy.run_path(str(source));offline_t,offline_c,*_=track['make_track']()
finally:
 os.chdir(previous_cwd)
t=np.arange(len(frames))/60;indices=np.flatnonzero((t>=offline_t[0])&(t<=offline_t[-1]));elapsed=t[indices]-offline_t[0]
original=base_frames[indices,0]+1j*base_frames[indices,1];offline=make_interp_spline(offline_t-offline_t[0],offline_c,k=5)(elapsed);ease=track['ease'];weight=ease((elapsed-3.7)/1.75)*(1-ease((elapsed-35.7)/1.9));overlay=(offline-original)*weight
observed=frames[indices,0]+1j*frames[indices,1];error=float(np.max(abs(original+overlay-observed)))
if error>1e-12:raise ValueError(f'spiral compositing mismatch: {error}')
signals=[]
for name,arr,label,source_description in [('recorded_remainder',original,'Original moving seed (unseparated)','Recorded input seed may include authored and audio-driven motion'),('spiral_overlay',overlay,'Spiral compositing adjustment','Original minus recorded input multiplied by original time-authored approach and release weights')]:
 for axis,values in [('re',arr.real),('im',arr.imag)]:signals.append({'id':f'{name}_{axis}','label':label,'source':source_description,'units':'complex c','values':values.tolist()})
signals.append({'id':'blend_weight','label':'Spiral blend weight','source':'Original seventh-degree approach and release automation','units':'dimensionless','values':weight.tolist()})
result={'reference_sha256':digest(score_path),'bands_sha256':digest(bands_path),'source_bands_sha256':digest(bands5_path),'historical_snapshot_sha256':digest(base_path),'historical_track_script_sha256':digest(source),'sample_rate_hz':60,'start_seconds':indices[0]/60,'end_seconds':(indices[-1]+1)/60,'max_reference_error':error,'signals':signals}
output.write_text(json.dumps(result,separators=(',',':'))+'\n',encoding='utf-8');print(f'{len(indices)} verified frames; maximum error {error:.3g}')
