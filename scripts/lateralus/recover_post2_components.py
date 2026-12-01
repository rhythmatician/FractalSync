"""Recover post-chorus 2 seed through nonlinear inputs and cardioid run.

Usage: python recover_post2_components.py SCORE BANDS3 BANDS5 BEFORE_REDO BEFORE_RUN OUTPUT
Wobble uses a symmetric Gaussian filter on the recorded pre-run seed, so it is
noncausal studio evidence; counterfactual interaction is kept explicitly.
"""
from pathlib import Path
import hashlib,json,math,sys
import numpy as np
from scipy.ndimage import gaussian_filter1d
score_path,b3,b5,redo_path,run_path,out=map(Path,sys.argv[1:])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8'))
score=load(score_path);frames=np.asarray(score['frames'],dtype=float);redo=np.asarray(load(redo_path)['frames'],dtype=float);previous=np.asarray(load(run_path)['frames'],dtype=float);bands=np.loadtxt(b3);b=np.loadtxt(b5)
if score['fps']!=60 or any(len(x)!=len(frames) for x in (redo,previous,bands,b)) or np.max(abs(bands[:,:3]-b[:,:3]))>1e-12:raise ValueError('Clock or band mismatch')
t=np.arange(len(frames))/60; low=np.zeros(len(t));high=np.zeros(len(t))
for i in range(1,len(t)):
 low[i]=low[i-1]+.16*(b[i,0]-low[i-1]);high[i]=high[i-1]+.16*(b[i,2]-high[i-1])
def ease(x):
 u=np.clip(x,0,1);return u**4*(35+u*(-84+u*(70-20*u)))
def smooth(x):
 u=np.clip(x,0,1);return u**3*(10-15*u+6*u*u)
def boundary(theta,radius):
 lam=np.exp(1j*theta);deriv=.5j*(lam-lam*lam);normal=-1j*deriv/abs(deriv);return lam/2-lam*lam/4+np.minimum(radius-1,.04*np.asarray(theta)**2)*normal
first,last=math.ceil(271.71*60-1e-9),289*60;n=last-first;times=t[first:last];base=np.zeros(n,complex);lo=np.zeros(n,complex);hi=np.zeros(n,complex);interaction=np.zeros(n,complex);wobble=np.zeros(n,complex)
pre=times<273;base[pre]=redo[first:last,0][pre]+1j*redo[first:last,1][pre]
m=(times>=273)&(times<280);idx=np.flatnonzero(m)+first;age=t[idx]-273;old=redo[idx,0]+1j*redo[idx,1];progress=np.clip(age/7,0,1);launch=ease((age-6.5)/1.7);settle=ease((age-12.8)/3.2);opening=ease(age/1.35)
def launch_path(low_input,high_input):
 real=-1-.38*ease(progress);imag=(.035+.30*progress)*(np.clip(high_input-.37,-.6,1)+.27*np.sin(age*3.3));drift=real+1j*imag;angle=2.35-1.22*ease((age-8)/4)+.30*np.sin(age*.95)+.18*(high_input-.5);radius=.249+.055*(low_input-.5);edge=-1+radius*np.exp(1j*angle);trajectory=drift+(edge-drift)*launch;trajectory+=(old-trajectory)*settle;return old+(trajectory-old)*opening
z00=launch_path(0.,0.);z10=launch_path(low[idx],0.);z01=launch_path(0.,high[idx]);z11=launch_path(low[idx],high[idx]);base[m]=z00;lo[m]=z10-z00;hi[m]=z01-z00;interaction[m]=z11-z10-z01+z00
noise=np.tanh((previous[:,1]-gaussian_filter1d(previous[:,1],8))/.035);radius=1.012+.004*noise;angle0,angle1=math.pi-.12,.18;grid=np.linspace(angle0,angle1,10000);points=boundary(grid,np.full_like(grid,1.008));distance=np.r_[0,np.cumsum(abs(np.diff(points)))];
m=(times>=280)&(times<281.6);idx=np.flatnonzero(m)+first;w=smooth((t[idx]-280)/1.6);old=previous[idx,0]+1j*previous[idx,1];base[m]=old+(boundary(angle0,1.012)-old)*w;wobble[m]=(boundary(angle0,radius[idx])-boundary(angle0,1.012))*w
finish=289-2/60;m=(times>=281.6)&(times<=finish);idx=np.flatnonzero(m)+first;u=(t[idx]-281.6)/(finish-281.6);theta=np.interp(u**2.1*distance[-1],distance,grid);base[m]=boundary(theta,1.012);wobble[m]=boundary(theta,radius[idx])-base[m]
# The original two-frame snap begins at the fully evaluated prior endpoint.
end_i=round(finish*60);u=(t[end_i]-281.6)/(finish-281.6);theta0=np.interp(u**2.1*distance[-1],distance,grid);z=boundary(theta0,radius[end_i]);target=complex(*previous[290*60,:2]);m=times>finish;idx=np.flatnonzero(m)+first;w=smooth((idx-end_i)/(289*60-end_i));base[m]=z+(target-z)*w
# Recover the prior generator seed, then carry its terms through the later
# nonlinear redo. Its coefficient is independent of the new low/high inputs.
mode_names=['default','base','cyan','magenta','radial','low'];mode_paths={name:redo_path.parent/f'post2-recovery-{name}.json' for name in mode_names};mode_frames={name:np.asarray(load(path)['frames'],dtype=float) for name,path in mode_paths.items()};source=(mode_frames['default'][first:last,0]+1j*mode_frames['default'][first:last,1]);saved=redo[first:last,0]+1j*redo[first:last,1];prior_region=times<280
source_error=float(np.max(abs((source-saved)[prior_region])))
if source_error>2e-12:raise ValueError(f'Prior source replay mismatch {source_error}')
reference_base=mode_frames['base'][first:last,0]+1j*mode_frames['base'][first:last,1];weight=np.zeros(n);weight[times<273]=1.;m=(times>=273)&(times<280);weight[m]=1-ease((times[m]-273)/1.35)+ease((times[m]-273)/1.35)*ease((times[m]-273-12.8)/3.2)
prior_terms={}
for name in ['cyan','magenta','radial','low']:
 value=mode_frames[name][first:last,0]+1j*mode_frames[name][first:last,1];prior_terms['prior_'+name]=(value-reference_base)*weight
prior_error=float(np.max(abs((reference_base+sum((mode_frames[name][first:last,0]+1j*mode_frames[name][first:last,1]-reference_base) for name in ['cyan','magenta','radial','low'])-source)[prior_region])))
if prior_error>2e-12:raise ValueError(f'Prior source components mismatch {prior_error}')
base-=sum(prior_terms.values())
actual=frames[first:last,0]+1j*frames[first:last,1];err=float(np.max(abs(base+lo+hi+interaction+wobble+sum(prior_terms.values())-actual)))
if err>2e-12:raise ValueError(f'Postchorus 2 mismatch {err}')
labels={'recorded_remainder':('Mixed baseline and route','Includes prior seed and timed geometry; prior seed can contain audio.'),'low':('Low-band counterfactual','Change due to smoothed low-band input with high-band held at zero.'),'high':('High-band counterfactual','Change due to smoothed high-band input with low-band held at zero.'),'interaction':('Coupled interaction','Residual of nonlinear low/high geometry when both sources are active.'),'wobble':('Offline cardioid wobble','Difference from nominal cardioid radius; uses symmetric Gaussian filter of the prior seed.'),'prior_cyan':('Prior solo cyan','Prior solo low-band cyan carried through the actual transition.'),'prior_magenta':('Prior solo magenta','Prior solo high-band magenta carried through the actual transition.'),'prior_radial':('Prior solo radial','Prior solo low-band orbital radius carried through the actual transition.'),'prior_low':('Prior post-chorus low','Prior low-band orbital radius carried through the actual transition.')}
signals=[]
for name,arr in [('recorded_remainder',base),('low',lo),('high',hi),('interaction',interaction),('wobble',wobble),*prior_terms.items()]:
 for axis,part in [('re',arr.real),('im',arr.imag)]:signals.append({'id':f'{name}_{axis}','label':labels[name][0],'source':labels[name][1],'units':'complex c','values':part.tolist()})
result={'reference_sha256':sha(score_path),'bands_sha256':sha(b3),'source_bands_sha256':sha(b5),'historical_snapshot_sha256':{'before_redo':sha(redo_path),'before_cardioid_run':sha(run_path)},'historical_replay_sha256':{name:sha(path) for name,path in mode_paths.items()},'sample_rate_hz':60,'start_seconds':first/60,'end_seconds':last/60,'max_reference_error':err,'signals':signals}
out.write_text(json.dumps(result,separators=(',',':'))+'\n',encoding='utf-8');print(f'{n} frames; approved score error {err:.3g}')
