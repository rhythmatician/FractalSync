"""Replay successful Human seed history and its low/high counterfactuals.

Usage: python recover_human_full_components.py SCORE BANDS3 BANDS5 HISTORY OUTPUT
Replay only successful session operations: the earlier silver and first
microdrift commands failed before writing. Historical retiming and endpoint
fitting use future recorded frames; effects are nonlinear and coupled.
"""
from pathlib import Path
import hashlib,json,sys
import numpy as np
from scipy.interpolate import BPoly
score_path,b3,b5,root,out=map(Path,sys.argv[1:])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8'))
score=load(score_path);frames=np.asarray(score['frames'],float);bands=np.loadtxt(b3);bands5=np.loadtxt(b5);n=len(frames)
if score['fps']!=60 or len(bands)!=n or len(bands5)!=n or np.max(abs(bands[:,:3]-bands5[:,:3]))>1e-12:raise ValueError('Clock or bands mismatch')
names=['default','base','low','high'];paths={name:root/f'human-full-recovery-{name}.json' for name in names};r={name:np.asarray(load(path)['frames'],float) for name,path in paths.items()};snapshot_names=['lateralus-before-human-silver.json','lateralus-before-human-acceleration.json','lateralus-human-before-runaway.json','lateralus-before-human-delay.json'];snap_paths={name:root/name for name in snapshot_names};snap={name:load(path) for name,path in snap_paths.items()};orig=np.asarray(snap[snapshot_names[0]]['frames'],float);t=np.arange(n)/60;e=lambda x:(u:=np.clip(x,0,1))**4*(35+u*(-84+u*(70-20*u)));oldfill=next(c[0] for c in snap[snapshot_names[0]]['cues'] if c[1]=='Human - drum fill');first,last=399*60,round(405.3*60);hold=complex(*orig[round(398.2*60),:2]);
if abs(hold-complex(-.745,-.113))>2e-12:raise ValueError('Original held seed is not the fixed spiral')
source_error=float(np.max(abs(r['default'][first:last,:2]-orig[first:last,:2])))
if source_error>2e-12:raise ValueError(f'Original fill source mismatch {source_error}')
def z(a):return a[:,0]+1j*a[:,1]
def simulate(mode):
 old=z(r[mode]);a=old.copy();i=np.flatnonzero((t>=399)&(t<400.95));a[i]=old[399*60];j=np.flatnonzero((t>=400.95)&(t<405.3));clock=(t[j]-(400.95-oldfill))*60;lo=np.floor(clock).astype(int);f=clock-lo;rep=old[lo]*(1-f)+old[lo+1]*f;w=e((t[j]-404)/1.3);a[j]=rep+(old[j]-rep)*w
 i=np.flatnonzero((t>=398.2)&(t<400.95));a[i]=hold;j=np.flatnonzero((t>=400.95)&(t<401.13));w=e((t[j]-400.95)/.18);a[j]=hold+(a[j]-hold)*w
 i=np.flatnonzero((t>=399)&(t<400.95));phase=2*np.pi*(t[i]-399)/3;delta=1.8e-6*(np.exp(1j*phase)-1)*e((t[i]-399)/.65);a[i]+=delta;j=np.flatnonzero((t>=400.95)&(t<401.25));a[j]+=delta[-1]*(1-e((t[j]-400.95)/.3));before_accel=a.copy()
 i=np.flatnonzero((t>=399)&(t<400.95));u=np.clip((t[i]-399)/1.95,0,1);start=a[399*60];dest=a[round(401.1*60)];direction=(dest-start)/abs(dest-start);delta=direction*2e-5*u**2;a[i]=start+delta;j=np.flatnonzero((t>=400.95)&(t<401.3));a[j]+=delta[-1]*(1-e((t[j]-400.95)/.35));sel=(t>=399)&(t<401.3);a[sel]=before_accel[sel]+128*(a[sel]-before_accel[sel]);before_runaway=a.copy()
 i=np.flatnonzero((t>=399)&(t<400.95));u=(t[i]-399)/1.95;start=a[399*60];dest=a[round(401.1*60)];direction=(dest-start)/abs(dest-start);c=start+direction*.012*u**3;a[i]=c;j=np.flatnonzero((t>=400.95)&(t<401.35));dt=t[j]-400.95;u0=(t[i[-1]]-399)/1.95;velocity=direction*.012*3*u0**2/1.95;candidate=c[-1]+velocity*(dt+1/60);w=e(dt/.4);a[j]=candidate+(a[j]-candidate)*w;before_delay=a.copy()
 endpoint=round(400.95*60);indices=np.arange(endpoint-5,endpoint+1);samples=a[indices];coef=np.polynomial.polynomial.polyfit((indices-endpoint)/60,samples,3);initial=a[399*60];curve=BPoly.from_derivatives([399.2,400.95],[[initial,0j,0j],[samples[-1],coef[1],2*coef[2]]]);i=np.flatnonzero((t>=399)&(t<400.95));a[i]=initial;mask=t[i]>=399.2;a[i[mask]]=curve(t[i[mask]])
 return before_accel,before_runaway,before_delay,a
stages=simulate('default');checks=[]
for arr,name in zip(stages[:3],snapshot_names[1:]):
 saved=z(np.asarray(snap[name]['frames'],float));checks.append(float(np.max(abs(arr[first:last]-saved[first:last]))))
expected=z(frames)[first:last];actual=stages[-1][first:last];error=float(np.max(abs(actual-expected)))
if max([error,source_error,*checks])>2e-12:raise ValueError(f'History mismatch source={source_error}, stages={checks}, final={error}')
base=simulate('base')[-1][first:last];low=simulate('low')[-1][first:last]-base;high=simulate('high')[-1][first:last]-base;interaction=actual-base-low-high
labels={'timed_baseline':('Human timed baseline','Original fill and held-vocal transformation with low/high source inputs off.'),'low':('Low-band fill response','Low-band counterfactual passed through historical retiming, normalized acceleration and Hermite fit.'),'high':('High-band fill response','High-band counterfactual passed through historical retiming, normalized acceleration and Hermite fit.'),'interaction':('Nonlinear Human interaction','Combined response minus isolated low/high counterfactuals, including direction normalization.')};signals=[]
for name,value in [('timed_baseline',base),('low',low),('high',high),('interaction',interaction)]:
 for axis,part in [('re',value.real),('im',value.imag)]:signals.append({'id':f'{name}_{axis}','label':labels[name][0],'source':labels[name][1],'units':'complex c','values':part.tolist()})
result={'reference_sha256':sha(score_path),'bands_sha256':sha(b3),'source_bands_sha256':sha(b5),'historical_snapshot_sha256':{name:sha(path) for name,path in snap_paths.items()},'historical_replay_sha256':{name:sha(path) for name,path in paths.items()},'sample_rate_hz':60,'start_seconds':first/60,'end_seconds':last/60,'max_reference_error':error,'max_stage_error':max(checks),'signals':signals,'provenance_note':'Successful commands only. Retiming and Hermite endpoint fitting use future studio samples; nonlinear acceleration direction couples low/high sources.'};out.write_text(json.dumps(result,separators=(',',':'))+'\n',encoding='utf-8');print(f'{last-first} frames; source {source_error:.3g}; stage errors {checks}; score {error:.3g}')
