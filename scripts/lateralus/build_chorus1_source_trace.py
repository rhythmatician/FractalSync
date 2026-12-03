"""Capture the original source-clock chorus mini camera compensation inputs.

Usage: python build_chorus1_source_trace.py SCORE BANDS3 BANDS5 SHALLOW MINI80 OUTPUT
The stored audio and source scores are studio history, not runtime input.
"""
from pathlib import Path
import hashlib,json,math,sys
import numpy as np
score_path,b3,b5,shallow_path,mini_path,out=map(Path,sys.argv[1:])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8'))
score=load(score_path);shallow=load(shallow_path);mini=load(mini_path);frames=np.asarray(score['frames'],float);base=np.asarray(shallow['frames'],float);target=np.asarray(mini['frames'],float);bands=np.loadtxt(b3);bands5=np.loadtxt(b5);n=len(frames)
if score['fps']!=60 or shallow['fps']!=60 or mini['fps']!=60 or any(len(x)!=n for x in (base,target,bands,bands5)) or np.max(abs(bands[:,:3]-bands5[:,:3]))>1e-12:raise ValueError('Clock or bands mismatch')
lo=np.zeros(n);hi=np.zeros(n);body=pulse=0.;att=[]
for i in range(n):
 if i:lo[i]=lo[i-1]+.1*(bands[i,0]-lo[i-1]);hi[i]=hi[i-1]+.1*(bands[i,2]-hi[i-1])
 body+=.09*(bands[i,0]-body);pulse=max(np.clip((bands[i,0]-body-.09)/.62,0,1),.84*pulse);att.append(pulse)
first,last=math.ceil(155.84*60),167*60;idx=np.arange(first,last);t=idx/60;e=lambda x:(u:=np.clip(x,0,1))**4*(35+u*(-84+u*(70-20*u)));w=e((t-155.84)/.8)*(1-e((t-166.2)/.8));c0=-.6942364732799464+.3690863564258329j;age=t-155.84;base_c=base[idx,0]+1j*base[idx,1];delta=.00016*(.44*np.exp(.58j*age)+.42*(lo[idx]-.48)+.32j*(hi[idx]-.34))*w;c=base_c+delta;z=c.copy();product=np.ones(len(c),complex);z0=c0;b0=1+0j
for _ in range(10):product*=2*z;z=z*z+c;b0*=2*z0;z0=z0*z0+c0
ratio=np.clip(abs(product)/abs(b0),.9,1.1);zoom=base[idx,4]*np.exp(w*np.log(ratio))*(1+.045*np.asarray(att)[idx]*w);rotation=base[idx,9]+w*np.clip(np.angle(product/b0),-.12,.12)
err_c=float(np.max(abs(c-(target[idx,0]+1j*target[idx,1]))));err_z=float(np.max(abs(zoom-target[idx,4])));err_r=float(np.max(abs(rotation-target[idx,9])))
if max(err_c,err_z,err_r)>1e-10:raise ValueError(f'Historical mini reconstruction mismatch c={err_c} zoom={err_z} rotation={err_r}')
result={'reference_sha256':sha(score_path),'bands_sha256':sha(b3),'source_bands_sha256':sha(b5),'shallow_sha256':sha(shallow_path),'mini80_sha256':sha(mini_path),'sample_rate_hz':60,'first_frame':first,'frames':[{'seed':[float(c_.real),float(c_.imag)],'zoom':float(z_), 'rotation':float(r_), 'attack':float(a_)} for c_,z_,r_,a_ in zip(base_c,base[idx,4],base[idx,9],np.asarray(att)[idx])], 'max_seed_error':err_c,'max_zoom_error':err_z,'max_rotation_error':err_r,'source':'pre-compensation studio source clock; original 80-fold mini uses ten-iterate derivative compensation and offline tail retime'};out.write_text(json.dumps(result,separators=(',',':'))+'\n',encoding='utf-8');print(f'{len(idx)} source frames; seed {err_c:.3g}, zoom {err_z:.3g}, rotation {err_r:.3g}')
