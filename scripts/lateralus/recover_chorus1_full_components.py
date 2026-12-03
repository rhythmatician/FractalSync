"""Recover Chorus 1 prior source terms through mini blend and studio retiming.

Usage: python recover_chorus1_full_components.py SCORE PARTIAL HISTORY OUTPUT
The partial artifact contains verified mini orbit, low/high and fitted terms.
Replays isolate outgoing lead-in, radial/cyan/cymbal and incoming post-low.
"""
from pathlib import Path
import hashlib,json,sys
import numpy as np
score_path,partial_path,root,out=map(Path,sys.argv[1:])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8'))
score=load(score_path);partial=load(partial_path);frames=np.asarray(score['frames'],float);n=len(frames)
if score['fps']!=60 or partial['reference_sha256']!=sha(score_path):raise ValueError('Wrong score or clock')
names=['default','base','radial','cyan','cymbal','bass','post_low'];paths={name:root/f'chorus1-full-recovery-{name}.json' for name in names};r={name:np.asarray(load(path)['frames'],float) for name,path in paths.items()};before_path=root/'lateralus-before-critical-chorus1.json';shallow_path=root/'lateralus-chorus1-shallow-mini.json';before=np.asarray(load(before_path)['frames'],float);shallow=np.asarray(load(shallow_path)['frames'],float);t=np.arange(n)/60;start,end=152.66,168.97;first,last=round(partial['start_seconds']*60),round(partial['end_seconds']*60);indices=np.arange(first,last)
z=lambda a:a[:,0]+1j*a[:,1];prior=z(r['default']); prior_base=z(r['base']);source_mask=(t>=start)&(t<end);source_error=float(np.max(abs(prior[source_mask]-z(before)[source_mask])))
if source_error>2e-12:raise ValueError(f'Original generator mismatch {source_error}')
def ease(x):
 u=np.clip(x,0,1);return u**4*(35+u*(-84+u*(70-20*u)))
strength=ease((t-start-.28)/1.05)*(1-ease((t-end+2.2)/2.2));strength[~source_mask]=0
center=complex(-.6942364732799464,.3690863564258329);shallow_check=prior+(center-prior)*strength;shallow_error=float(np.max(abs((shallow_check-z(shallow))[source_mask])))
if shallow_error>2e-12:raise ValueError(f'Mini blend mismatch {shallow_error}')
source_terms={'timed_baseline':prior_base*(1-strength)+center*strength}
for name in ['radial','cyan','cymbal','bass','post_low']:source_terms['prior_'+name]=(z(r[name])-prior_base)*(1-strength)
source_terms['prior_interaction']=(prior-prior_base-sum(z(r[name])-prior_base for name in ['radial','cyan','cymbal','bass','post_low']))*(1-strength)
clock=t[indices].copy();mask=clock>=166.2;clock[mask]-=ease((clock[mask]-166.2)/4.6)
terms={name:np.interp(clock,t,value.real)+1j*np.interp(clock,t,value.imag) for name,value in source_terms.items()}
partial_s={v['id']:np.asarray(v['values']) for v in partial['signals']}
for name in ['slow_orbit','low_rms','high_rms','fitted_low','fitted_high']:terms[name]=partial_s[name+'_re']+1j*partial_s[name+'_im']
actual=frames[indices,0]+1j*frames[indices,1];error=float(np.max(abs(sum(terms.values())-actual)))
if error>2e-12:raise ValueError(f'Approved score mismatch {error}')
labels={'timed_baseline':('Mini and route baseline','Prior timed path blended toward selected mini-Julia center.'),'prior_radial':('Prior radial low RMS','Outgoing/chorus radial response through original mini blend and time warp.'),'prior_cyan':('Prior cyan low RMS','Outgoing/chorus cyan response through original mini blend and time warp.'),'prior_cymbal':('Prior cymbal','Cymbal displacement through original mini blend and time warp.'),'prior_bass':('Outgoing lead-in bass','Previous lead-in low-band response through original blend and time warp.'),'prior_post_low':('Incoming post-chorus low','Incoming post-chorus low-band response through the original time warp.'),'prior_interaction':('Prior nonlinear interaction','Combined prior generator response minus isolated source counterfactuals.'),'slow_orbit':('Mini slow orbit','Verified timed mini-Julia orbit.'),'low_rms':('Mini low RMS','Verified centered and smoothed low RMS contribution.'),'high_rms':('Mini high RMS','Verified centered and smoothed high RMS contribution.'),'fitted_low':('Empirical low correction','Offline Gaussian-filtered, fitted low-band correction.'),'fitted_high':('Empirical high correction','Offline Gaussian-filtered, fitted high-band correction.')};signals=[]
for name,value in terms.items():
 for axis,part in [('re',value.real),('im',value.imag)]:signals.append({'id':f'{name}_{axis}','label':labels[name][0],'source':labels[name][1],'units':'complex c','values':part.tolist()})
result={'reference_sha256':sha(score_path),'bands_sha256':partial['bands_sha256'],'source_bands_sha256':partial['source_bands_sha256'],'partial_evidence_sha256':sha(partial_path),'historical_replay_sha256':{name:sha(path) for name,path in paths.items()},'historical_snapshot_sha256':{'before_mini':sha(before_path),'mini_blend':sha(shallow_path)},'sample_rate_hz':60,'start_seconds':first/60,'end_seconds':last/60,'max_reference_error':error,'max_source_error':source_error,'max_mini_blend_error':shallow_error,'signals':signals,'provenance_note':'Counterfactual prior sources retain nonlinear interaction. Fitted entrance correction and time warp use offline recorded inputs.'};out.write_text(json.dumps(result,separators=(',',':'))+'\n',encoding='utf-8');print(f'{last-first} frames; original source {source_error:.3g}; mini blend {shallow_error:.3g}; approved score {error:.3g}')
