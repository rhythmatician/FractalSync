"""Recover known Chorus 1 Cartesian seed terms from local studio history.

Usage: python recover_chorus1_components.py SCORE BANDS3 BANDS5 HISTORY_DIR OUTPUT
Historical snapshots and noncausal studio signals are required; this artifact
is evidence, not a runtime model or a guarantee that the residual is authored.
"""
from pathlib import Path
import hashlib, json, sys
import numpy as np
from scipy.ndimage import gaussian_filter1d

score_path, bands3_path, bands5_path, history, output = map(Path,sys.argv[1:])
def read(name):
    return np.asarray(json.loads((history/name).read_text(encoding='utf-8'))['frames'],dtype=float)
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def ease(x):
    u=np.clip(x,0,1)
    return u**4*(35-84*u+70*u*u-20*u**3)
score=json.loads(score_path.read_text(encoding='utf-8')); frames=np.asarray(score['frames'],dtype=float)
if score['fps']!=60: raise ValueError('expected studio 60 Hz clock')
backup=read('lateralus-before-chorus1-continuous-rms.json')
shallow=read('lateralus-chorus1-shallow-mini.json')
mini80=read('lateralus-chorus1-moving-mini-80.json')
longer=read('lateralus-chorus1-longer-mini.json')
bands=np.loadtxt(bands3_path); bands5=np.loadtxt(bands5_path)
if len(bands)!=len(frames) or len(bands5)!=len(frames) or np.max(abs(bands[:,:3]-bands5[:,:3]))>1e-12: raise ValueError('band clock or source mismatch')
t=np.arange(len(frames))/60
filtered=np.zeros((len(frames),2))
for i in range(1,len(frames)):
    filtered[i]=filtered[i-1]+.1*(bands5[i,[0,2]]-filtered[i-1])
mini_weight=ease((t-155.84)/.8)*(1-ease((t-166.2)/.8))
mini_weight[(t<155.84)|(t>=167)]=0
base_angle=.58*(t-155.84)
mini_orbit=.00016*.44*mini_weight*np.exp(1j*base_angle)
mini_low=.00016*.42*mini_weight*(filtered[:,0]-.48)
mini_high=1j*.00016*.32*mini_weight*(filtered[:,1]-.34)
mini_delta=mini_orbit+mini_low+mini_high
select=(t>=155.84)&(t<167)
observed=(mini80[:,0]-shallow[:,0])+1j*(mini80[:,1]-shallow[:,1])
mini_error=float(np.max(np.abs((observed-mini_delta)[select])))
if mini_error>1e-12: raise ValueError(f'mini generation mismatch: {mini_error}')
# The historic post-chorus edit interpolates all columns on this warped clock.
mask=(t>=166.2)&(t<170.8); clock=(t[mask]-ease((t[mask]-166.2)/4.6))*60
left=np.floor(clock).astype(int); fraction=clock-left
for arr in (mini_orbit,mini_low,mini_high):
    arr[mask]=arr[left]*(1-fraction)+arr[left+1]*fraction
approach_weight=ease((t-153.35)/.65); approach_weight[(t<153.35)|(t>=155.84)]=0
approach_orbit=.00008*.44*approach_weight*np.exp(1j*base_angle)
approach_low=.00008*.42*approach_weight*(filtered[:,0]-.48)
approach_high=1j*.00008*.32*approach_weight*(filtered[:,1]-.34)
approach=approach_orbit+approach_low+approach_high
entrance=(t>=153.35)&(t<155.84)
observed=(backup[:,0]-longer[:,0])+1j*(backup[:,1]-longer[:,1])
approach_error=float(np.max(np.abs((observed-approach)[entrance])))
if approach_error>1e-12: raise ValueError(f'approach mismatch: {approach_error}')
channels=bands[:,[0,2]]-gaussian_filter1d(bands[:,[0,2]],18,axis=0)
channels=np.vstack((np.repeat(channels[:1],3,axis=0),channels[:-3]))
segment=backup[round(156*60):round(167*60),:2]
coef=np.linalg.lstsq(channels[round(156*60):round(167*60)],segment-gaussian_filter1d(segment,18,axis=0),rcond=None)[0]
fit_weight=ease((t-153.55)/.3)*(1-ease((t-155.55)/.3))
fit_low=(channels[:,0]*fit_weight)*(coef[0,0]+1j*coef[0,1])
fit_high=(channels[:,1]*fit_weight)*(coef[1,0]+1j*coef[1,1])
correction=fit_low+fit_high
actual=(frames[:,0]-backup[:,0])+1j*(frames[:,1]-backup[:,1])
section=(t>=152.66)&(t<169.97)
correction_error=float(np.max(np.abs((actual-correction)[section])))
if correction_error>1e-12: raise ValueError(f'continuity correction mismatch: {correction_error}')
terms={'slow_orbit':mini_orbit+approach_orbit,'low_rms':mini_low+approach_low,'high_rms':mini_high+approach_high,'fitted_low':fit_low,'fitted_high':fit_high}
known=sum(terms.values()); actual_seed=frames[:,0]+1j*frames[:,1];terms={'recorded_remainder':actual_seed-known,**terms}
first=round(152.66*60);last=round(169.97*60)
labels={'recorded_remainder':'Recorded remainder; may contain additional audio-dependent motion','slow_orbit':'Recovered slow orbit, including historic retiming','low_rms':'Recovered centered low RMS Cartesian response','high_rms':'Recovered centered high RMS Cartesian response','fitted_low':'Empirical noncausal low-band correction','fitted_high':'Empirical noncausal high-band correction'}
signals=[]
for name,data in terms.items():
 for suffix,values in (('re',data.real),('im',data.imag)):
  signals.append({'id':f'{name}_{suffix}','label':labels[name],'source':'Recovered from historical studio snapshots and session command; fitted terms use offline Gaussian filtering and 156–167 s calibration','units':'complex c','values':values[first:last].tolist()})
out={'reference_sha256':digest(score_path),'bands_sha256':digest(bands3_path),'source_bands_sha256':digest(bands5_path),'historical_snapshot_sha256':{n:digest(history/n) for n in ['lateralus-before-chorus1-continuous-rms.json','lateralus-chorus1-shallow-mini.json','lateralus-chorus1-moving-mini-80.json','lateralus-chorus1-longer-mini.json']},'sample_rate_hz':60,'start_seconds':first/60,'end_seconds':last/60,'max_recovery_error':max(mini_error,approach_error,correction_error),'fit_coefficients':coef.tolist(),'signals':signals}
output.write_text(json.dumps(out,separators=(',',':'))+'\n',encoding='utf-8')
print(f'{last-first} frames; mini {mini_error:.3g}, approach {approach_error:.3g}, empirical {correction_error:.3g}')
