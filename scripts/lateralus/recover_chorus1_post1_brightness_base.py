"""Recover original Chorus1/Post1 brightness base and time-warp source clocks."""
from pathlib import Path
import hashlib,json,math
D=Path(__file__).resolve().parents[2]/'docs/research/lateralus';raw=Path('C:/Users/JeffHall/git/FractalSync/tmp/live-setlist/lateralus-full-bands.txt').read_bytes();sr=(D/'choreography-snapshot.json').read_bytes();sha=lambda b:hashlib.sha256(b).hexdigest()
def smooth(v):
 u=max(0.,min(1.,v));return u**3*(10+u*(-15+6*u))
def ease(v):
 u=max(0.,min(1.,v));return u**4*(35+u*(-84+u*(70-20*u)))
first,last=math.ceil(152.66*60),math.ceil((178.68+.7)*60)-1;files={};pieces=[]
for label in ['chorus1','postchorus1','verse2']:
 p=D/f'choreography-{label}-brightness-components.json';b=p.read_bytes();d=json.loads(b);files[p.name]=sha(b)
 if d['reference_sha256']!=sha(sr) or d['bands_sha256']!=sha(raw):raise ValueError('identity')
 pieces.append((round(d['start_seconds']*60),{x['id']:x['values'] for x in d['components']}))
taps=[];err=0.
for i in range(first,last+1):
 t=i/60
 if i>=pieces[2][0]:a=1-smooth((t-178.68)/.7);b=0.;tl=tr=t
 elif t<166.2:a=smooth((t-152.66)/.7);b=0.;tl=tr=t
 elif t<170.8:
  st=t-ease((t-166.2)/4.6);clock=st*60;left=math.floor(clock);f=clock-left;a=1-f;b=f;tl=left/60;tr=(left+1)/60
 else:a=1.;b=0.;tl=tr=t
 taps.append([a,b,tl,tr]);k=max(j for j,(start,_) in enumerate(pieces) if start<=i);start,x=pieces[k];expected=x['baseline'][i-start];err=max(err,abs(expected-(.55+.1*(a+b))))
if err>1e-12:raise ValueError(f'mismatch {err}')
out={'version':1,'reference_sha256':sha(sr),'bands_sha256':sha(raw),'fps':60,'first_frame':first,'end_frame_inclusive':last,'reference_target':.65,'taps':taps,'component_sha256':files,'verification':{'max_error':err},'limitations':'Historical future-dependent time warp preserved per source tap; varying target keys are an explicit source-time extension. Studio score and offline insert separate.'}
(D/'chorus1-post1-brightness-base-source.json').write_text(json.dumps(out,separators=(',',':'))+'\n',encoding='utf-8');print(first,last,len(taps),err)
