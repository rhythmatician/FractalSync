"""Recover Chorus1 high/Post1 low brightness drives including original time-warp taps."""
from pathlib import Path
import hashlib,json,math
D=Path(__file__).resolve().parents[2]/'docs/research/lateralus';raw=Path('C:/Users/JeffHall/git/FractalSync/tmp/live-setlist/lateralus-full-bands.txt').read_bytes();sr=(D/'choreography-snapshot.json').read_bytes();rows=[[float(x) for x in l.split()] for l in raw.decode().splitlines()];sha=lambda b:hashlib.sha256(b).hexdigest()
def smooth(v):
 u=max(0.,min(1.,v));return u**3*(10+u*(-15+6*u))
def ease(v):
 u=max(0.,min(1.,v));return u**4*(35+u*(-84+u*(70-20*u)))
first,last=math.ceil(152.66*60),math.ceil((178.68+.7)*60)-1;files={};pieces=[]
for label in ['chorus1','postchorus1','verse2']:
 p=D/f'choreography-{label}-brightness-components.json';b=p.read_bytes();d=json.loads(b);files[p.name]=sha(b)
 if d['reference_sha256']!=sha(sr) or d['bands_sha256']!=sha(raw):raise ValueError('identity')
 pieces.append((round(d['start_seconds']*60),{x['id']:x['values'] for x in d['components']}))
drives=[];err=0.
for i in range(first,last+1):
 t=i/60
 if i>=pieces[2][0]:
  a=rows[i][0]*(1-smooth((t-178.68)/.7));b=c=d=0.;tl=tr=t
 elif t<166.2:
  a=c=d=0.;b=rows[i][2]*smooth((t-152.66)/.7);tl=tr=t
 else:
  sample=t-ease((t-166.2)/4.6) if t<170.8 else t;clock=sample*60;left=math.floor(clock);f=clock-left;tl=left/60;tr=(left+1)/60
  def terms(k):
   w=smooth((k/60-168.97)/.7);return rows[k][0]*w,rows[k][2]*(1-w)
  ll,hl=terms(left);lr,hr=terms(left+1);a=(1-f)*ll;b=(1-f)*hl;c=f*lr;d=f*hr
 drives.append([a,b,c,d,tl,tr]);k=max(j for j,(start,_) in enumerate(pieces) if start<=i);start,x=pieces[k];j=i-start
 if k<2:expected_low=x['low_band'][j];expected_high=x['high_band'][j]
 else:expected_low=x['outgoing_low'][j];expected_high=0.
 err=max(err,abs(expected_low-.2*(a+c)),abs(expected_high-.18*(b+d)))
if err>1e-12:raise ValueError(f'mismatch {err}')
out={'version':1,'reference_sha256':sha(sr),'bands_sha256':sha(raw),'fps':60,'first_frame':first,'end_frame_inclusive':last,'reference_low_gain':.2,'reference_high_gain':.18,'taps':drives,'component_sha256':files,'verification':{'max_error':err},'limitations':'Pinned studio bands, historical future-dependent time warp and per-tap source clocks. Verse2 outgoing low uses current time. Offline insert separate.'}
(D/'chorus1-post1-brightness-drives.json').write_text(json.dumps(out,separators=(',',':'))+'\n',encoding='utf-8');print(first,last,len(drives),err)
