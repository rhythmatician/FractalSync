"""Recover retimed post-chorus handoff seed source counterfactuals.

Usage: python recover_post1_handoff_components.py SCORE BANDS3 BANDS5 REPLAY_DIR OUTPUT
Inspection modes disable outgoing radial/cyan or incoming low response. Their
nonlinear interaction and the original offline source-clock warp are retained.
"""
from pathlib import Path
import hashlib,json,sys
import numpy as np
score_path,b3,b5,root,out=map(Path,sys.argv[1:])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8'))
score=load(score_path);frames=np.asarray(score['frames'],float);bands=np.loadtxt(b3);bands5=np.loadtxt(b5)
if score['fps']!=60 or len(bands)!=len(frames) or len(bands5)!=len(frames) or np.max(abs(bands[:,:3]-bands5[:,:3]))>1e-12:raise ValueError('Clock or bands mismatch')
names=['default','base','radial','cyan','low'];paths={n:root/f'post1-recovery-{n}.json' for n in names};arr={n:np.asarray(load(p)['frames'],float) for n,p in paths.items()};t=np.arange(len(frames))/60;first,last=10198,10248;at=t[first:last];u=np.clip((at-166.2)/4.6,0,1);shift=-u**4*(35+u*(-84+u*(70-20*u)));sample=at+shift
def evaluate(name):
 return np.interp(sample,t,arr[name][:,0])+1j*np.interp(sample,t,arr[name][:,1])
base=evaluate('base');actual=evaluate('default');terms={'anchor':base}
for name in ['radial','cyan','low']:terms[name]=evaluate(name)-base
terms['interaction']=actual-sum(terms.values());expected=frames[first:last,0]+1j*frames[first:last,1];error=float(np.max(abs(actual-expected)))
if error>2e-12:raise ValueError(f'Approved score mismatch {error}')
labels={'anchor':('Timed handoff baseline','Original outgoing/incoming timed geometry, with audited low-band sources off.'),'radial':('Outgoing low-band radius','Outgoing chorus radial counterfactual after original blend and clock warp.'),'cyan':('Outgoing low-band cyan','Outgoing chorus cyan counterfactual after original blend and clock warp.'),'low':('Incoming low-band radius','Incoming post-chorus radial low-band counterfactual after original blend and clock warp.'),'interaction':('Coupled interaction','Nonlinear difference between combined and isolated radial/cyan effects.')};signals=[]
for name,value in terms.items():
 for axis,part in [('re',value.real),('im',value.imag)]:signals.append({'id':f'{name}_{axis}','label':labels[name][0],'source':labels[name][1],'units':'complex c','values':part.tolist()})
signals.append({'id':'source_clock_shift','label':'Source clock shift','source':'Original seventh-degree studio retiming, evaluated on recorded inputs.','units':'seconds','values':shift.tolist()})
result={'reference_sha256':sha(score_path),'bands_sha256':sha(b3),'source_bands_sha256':sha(b5),'historical_replay_sha256':{name:sha(p) for name,p in paths.items()},'sample_rate_hz':60,'start_seconds':first/60,'end_seconds':last/60,'max_reference_error':error,'signals':signals};out.write_text(json.dumps(result,separators=(',',':'))+'\n',encoding='utf-8');print(f'{last-first} frames; approved score error {error:.3g}')
