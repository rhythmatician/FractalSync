"""Recover post-chorus 2 c from the full historical source/filter chain.

Usage: python recover_post2_full_components.py SCORE BANDS3 BANDS5 BEFORE_REDO BEFORE_RUN REPLAY_DIR OUTPUT
One-source counterfactuals are relative to a zeroed baseline. Their nonlinear
interactions, including the tanh/Gaussian-derived wobble, are retained as an
explicit interaction. Gaussian operations use future samples (studio-only).
"""
from pathlib import Path
import hashlib,json,math,sys
import numpy as np
from scipy.ndimage import gaussian_filter1d
score_path,b3,b5,redo_path,run_path,root,out=map(Path,sys.argv[1:])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8'))
score=load(score_path);frames=np.asarray(score['frames'],float);redo=np.asarray(load(redo_path)['frames'],float);prior=np.asarray(load(run_path)['frames'],float);bands=np.loadtxt(b3);b=np.loadtxt(b5);count=len(frames)
if score['fps']!=60 or any(len(v)!=count for v in (redo,prior,bands,b)) or np.max(abs(bands[:,:3]-b[:,:3]))>1e-12:raise ValueError('Clock or bands mismatch')
names=['default','base','cyan','magenta','radial','low'];paths={name:root/f'post2-recovery-{name}.json' for name in names};r={name:np.asarray(load(path)['frames'],float) for name,path in paths.items()};t=np.arange(count)/60
low=np.zeros(count);high=np.zeros(count)
for i in range(1,count):low[i]=low[i-1]+.16*(b[i,0]-low[i-1]);high[i]=high[i-1]+.16*(b[i,2]-high[i-1])
def ease(x):
 u=np.clip(x,0,1);return u**4*(35+u*(-84+u*(70-20*u)))
def smooth(x):
 u=np.clip(x,0,1);return u**3*(10-15*u+6*u*u)
def boundary(theta,radius):
 lam=np.exp(1j*theta);deriv=.5j*(lam-lam*lam);normal=-1j*deriv/abs(deriv);return lam/2-lam*lam/4+np.minimum(radius-1,.04*np.asarray(theta)**2)*normal
first,last=math.ceil(271.71*60-1e-9),289*60;finish_i=289*60-2;angle0,angle1=math.pi-.12,.18;grid=np.linspace(angle0,angle1,10000);points=boundary(grid,np.full_like(grid,1.008));distance=np.r_[0,np.cumsum(abs(np.diff(points)))]
def generate(mode,low_input,high_input):
 original=r[mode][:,0]+1j*r[mode][:,1];a=original.copy()
 idx=np.flatnonzero((t>=273)&(t<289));age=t[idx]-273;old=a[idx];progress=np.clip(age/7,0,1);launch=ease((age-6.5)/1.7);settle=ease((age-12.8)/3.2);real=-1-.38*ease(progress);imag=(.035+.30*progress)*(np.clip(high_input[idx]-.37,-.6,1)+.27*np.sin(age*3.3));drift=real+1j*imag;angle=2.35-1.22*ease((age-8)/4)+.30*np.sin(age*.95)+.18*(high_input[idx]-.5);radius=.249+.055*(low_input[idx]-.5);edge=-1+radius*np.exp(1j*angle);trajectory=drift+(edge-drift)*launch;trajectory+=(old-trajectory)*settle;opening=ease(age/1.35);a[idx]=old+(trajectory-old)*opening
 idx=np.flatnonzero((t>=285)&(t<289));age=t[idx]-273;old=a[idx];build=np.clip((age-8)/8,0,1);angle=2.35-1.22*ease((age-8)/4)+(.30+.25*build)*np.sin(age*(.95+.15*build))+(.18+.12*build)*(high_input[idx]-.5);radius=.249+(.055+.09*build)*(low_input[idx]-.5);edge=-1+radius*np.exp(1j*angle);mix=ease((t[idx]-285)/1);a[idx]=old+(edge-old)*mix
 idx=np.flatnonzero((t>=289)&(t<289.5));arrival=a[idx];start=a[289*60-1];w=ease((t[idx]-289)/.5);a[idx]=start+(arrival-start)*w
 return a
def final_route(source):
 result=source.copy();noise=np.tanh((source.imag-gaussian_filter1d(source.imag,8))/.035);radius=1.012+.004*noise
 idx=np.arange(round(281.6*60),finish_i+1);u=(t[idx]-281.6)/((finish_i/60)-281.6);theta=np.interp(u**2.1*distance[-1],distance,grid);result[idx]=boundary(theta,radius[idx])
 idx=np.arange(280*60,round(281.6*60));w=smooth((t[idx]-280)/1.6);target=boundary(angle0,radius[idx]);result[idx]=source[idx]+(target-source[idx])*w
 z=result[finish_i];target=source[290*60]
 for i in range(finish_i+1,289*60+1):result[i]=z+(target-z)*smooth((i-finish_i)/(289*60-finish_i))
 return result
zero=np.zeros(count);prior_rebuilt=generate('default',low,high);prior_actual=prior[:,0]+1j*prior[:,1];before_error=float(np.max(abs(prior_rebuilt[273*60:round(289.5*60)]-prior_actual[273*60:round(289.5*60)])))
if before_error>2e-12:raise ValueError(f'Historical prior mismatch {before_error}')
base=final_route(generate('base',zero,zero))[first:last]; actual=final_route(prior_rebuilt)[first:last];terms={'timed_baseline':base}
for name in ['cyan','magenta','radial','low']:
 terms['prior_'+name]=final_route(generate(name,zero,zero))[first:last]-base
terms['low']=final_route(generate('base',low,zero))[first:last]-base;terms['high']=final_route(generate('base',zero,high))[first:last]-base;terms['interaction']=actual-sum(terms.values());expected=frames[first:last,0]+1j*frames[first:last,1];error=float(np.max(abs(actual-expected)))
if error>2e-12:raise ValueError(f'Approved score mismatch {error}')
labels={'timed_baseline':('Timed baseline','Zeroed-input trajectory through original prior edits and cardioid run.'),'prior_cyan':('Prior solo cyan','Prior-solo cyan counterfactual through original nonlinear and filtered trajectory.'),'prior_magenta':('Prior solo magenta','Prior-solo magenta counterfactual through original nonlinear and filtered trajectory.'),'prior_radial':('Prior solo radius','Prior-solo low-band orbital-radius counterfactual.'),'prior_low':('Prior post-chorus low','Prior post-chorus low-band radius counterfactual.'),'low':('Post-chorus low','Smoothed low-band counterfactual through nonlinear geometry and wobble filter.'),'high':('Post-chorus high','Smoothed high-band counterfactual through nonlinear geometry and wobble filter.'),'interaction':('Nonlinear interaction','Actual combined response minus isolated source counterfactuals; includes filter/tanh coupling.')}
signals=[]
for name,value in terms.items():
 for axis,part in [('re',value.real),('im',value.imag)]:signals.append({'id':f'{name}_{axis}','label':labels[name][0],'source':labels[name][1],'units':'complex c','values':part.tolist()})
result={'reference_sha256':sha(score_path),'bands_sha256':sha(b3),'source_bands_sha256':sha(b5),'historical_snapshot_sha256':{'before_redo':sha(redo_path),'before_cardioid_run':sha(run_path)},'historical_replay_sha256':{name:sha(path) for name,path in paths.items()},'sample_rate_hz':60,'start_seconds':first/60,'end_seconds':last/60,'max_reference_error':error,'max_prior_error':before_error,'signals':signals,'provenance_note':'Symmetric Gaussian filter is noncausal. Counterfactual terms depend on shared nonlinear operations; interaction must be retained.'};out.write_text(json.dumps(result,separators=(',',':'))+'\n',encoding='utf-8');print(f'{last-first} frames; prior error {before_error:.3g}; score error {error:.3g}')
