"""Verify roll-dependent camera-center correction against original live script."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
from scipy.interpolate import make_interp_spline
ROOT=Path(__file__).resolve().parents[2]
d=json.loads((ROOT/'docs/research/lateralus/live-spiral-inputs.json').read_bytes())
p=json.loads((ROOT/'docs/research/lateralus/swing-live-rotation-counterfactual.json').read_bytes())
if d['reference_sha256']!=p['reference_sha256']:raise ValueError('reference mismatch')
fps=d['fps'];first=d['first_frame'];old=np.asarray(d['base_frames']);ot=np.asarray(d['offline_time']);section=np.arange(first,first+len(old))/fps-ot[0]
def ease(x):
 u=np.clip(x,0,1);return u**4*(35+u*(-84+u*(70-20*u)))
def mix(a,b,w):return a+(b-a)*w
def interp(track):return make_interp_spline(ot-ot[0],np.asarray(track),k=5)(section)
roll=interp(d['offline_rotation']);roll+=2*np.pi*round((old[0,5]-roll[0])/(2*np.pi))
roll=mix(old[:,5],roll,ease(section/3.2))
logzoom=interp(np.log(d['offline_zoom']));cap=np.log(24576.);peak=np.log(max(d['offline_zoom']))
approach=np.log(20.)+(logzoom-np.log(20.))*(cap-np.log(20.))/(peak-np.log(20.))
reveal=np.log(8.)+(logzoom-np.log(8.))*(cap-np.log(8.))/(peak-np.log(8.))
lens=mix(approach,reveal,ease((section-10.2)/1.3));lens=mix(lens,logzoom,ease((section-31)/2.1));lens=mix(np.log(old[:,4]),lens,ease((section-4.1)/1.45));scale=np.exp(lens)
rim=.38*ease((section-1.8)/1.6)*(1-ease((section-7.55)/3.35));drop=.21*ease((section-9.6)/1.8)*(1-ease((section-13)/3.))
factor=(rim-drop)*2.7/scale*(1-ease((section-18)/10.7))*(1-ease((section-30)/2.5))*ease((section-2.35)/1.75)*(1-ease((section-35.7)/1.9))
# The original near geometry is only active before 33.85 seconds.
factor[section>=33.85]=0
first_probe=p['first_frame']; end_probe=p['end_frame_exclusive'];ix=np.arange(first_probe,end_probe)-first
expected=np.asarray(p['deltas_center_re_im_rotation']);stored_roll_delta=expected[:,2]
# Undo the final release on the roll to recover the roll used by near geometry.
release=1-ease((section[ix]-35.7)/1.9);delta=np.divide(stored_roll_delta,release,out=np.zeros_like(release),where=release!=0)
change=1j*(np.exp(-1j*(roll[ix]+delta))-np.exp(-1j*roll[ix]))*factor[ix]
error=float(np.max(abs(np.column_stack((change.real,change.imag))-expected[:,:2])))
if error>1e-12:raise ValueError(f'camera center correction error: {error}')
print('Live rim center correction agrees with original shot: max error',error)

if len(sys.argv)==2:
 path=Path(sys.argv[1]);source=(ROOT/'docs/research/lateralus/live-spiral-inputs.json').read_bytes()
 artifact={'version':1,'reference_sha256':d['reference_sha256'],'source_sha256':hashlib.sha256(source).hexdigest(),'fps':fps,'first_frame':first,'offline_initial_roll':float(interp(d['offline_rotation'])[0]),'reference_input_initial_roll':float(old[0,5]),'reference_pre_release_roll':roll.tolist(),'reference_input_roll':old[:,5].tolist(),'rim_factor':factor.tolist(),'roll_input_weight':((1-ease(section/3.2))*(1-ease((section-35.7)/1.9))+ease((section-35.7)/1.9)).tolist(),'pre_release_input_weight':(1-ease(section/3.2)).tolist(),'limitations':'Recorded studio c and zoom; reject changed seed, zoom, live geometry or roll branch.'}
 path.write_text(json.dumps(artifact,separators=(',',':'))+'\n')
 print('Captured',path)
