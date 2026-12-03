"""Reconstruct Post2 chaos brightness signals and held bridge transition."""
from pathlib import Path
import hashlib,json,math
D=Path(__file__).resolve().parents[2]/'docs/research/lateralus';raw=Path('C:/Users/JeffHall/git/FractalSync/tmp/live-setlist/lateralus-full-bands.txt').read_bytes();sr=(D/'choreography-snapshot.json').read_bytes();rows=[[float(x) for x in l.split()] for l in raw.decode().splitlines()];sha=lambda b:hashlib.sha256(b).hexdigest();lo=[0.]*len(rows);hi=[0.]*len(rows)
for i in range(1,len(rows)):lo[i]=lo[i-1]+.16*(rows[i][0]-lo[i-1]);hi[i]=hi[i-1]+.16*(rows[i][2]-hi[i-1])
def smooth(v):
 u=max(0.,min(1.,v));return u**3*(10+u*(-15+6*u))
def ease(v):
 u=max(0.,min(1.,v));return u**4*(35+u*(-84+u*(70-20*u)))
def clip(v):return max(0.,min(1.5,v))
first,last=16303,17369;live_low=[];live_high=[];held_low=[];held_high=[];held_clock=[];files={};data={}
for label in ['postchorus2','bridge-quiet']:
 p=D/f'choreography-{label}-brightness-components.json';b=p.read_bytes();d=json.loads(b);files[p.name]=sha(b)
 if d['reference_sha256']!=sha(sr) or d['bands_sha256']!=sha(raw):raise ValueError('identity')
 data[label]=(round(d['start_seconds']*60),{x['id']:x['values'] for x in d['components']})
maxerr=0.
for i in range(first,last+1):
 t=i/60
 if i<17340:
  w0=ease((t-273)/1.35)*(1-ease((t-285.8)/3.2));w1=ease(t-285);w=w0+(1-w0)*w1
  a,b=w*clip(lo[i]),w*clip(hi[i]);c=d=0.;clock=t;start,x=data['postchorus2'];names=('chaos_low','chaos_high')
 else:
  factor=smooth((t-289)/83)*smooth((t-289)/.5);fade=(1-ease((t-289)/.5))*(1-factor)
  a=b=0.;c=clip(lo[17339])*fade;d=clip(hi[17339])*fade;clock=17339/60;start,x=data['bridge-quiet'];names=('held_chaos_low','held_chaos_high')
 live_low.append(a);live_high.append(b);held_low.append(c);held_high.append(d);held_clock.append(clock);j=i-start
 maxerr=max(maxerr,abs(x[names[0]][j]-.12*(a+c)),abs(x[names[1]][j]-.23*(b+d)))
if maxerr>1e-12:raise ValueError(f'mismatch {maxerr}')
out={'version':1,'reference_sha256':sha(sr),'bands_sha256':sha(raw),'fps':60,'first_frame':first,'end_frame_inclusive':last,'reference_low_gain':.12,'reference_high_gain':.23,'live_low':live_low,'live_high':live_high,'held_low':held_low,'held_high':held_high,'held_clock':held_clock,'component_sha256':files,'verification':{'max_error':maxerr},'limitations':'Recorded studio RMS, one-pole .16 and fixed bridge-entry hold. Original raw-low incoming route and bridge build separate. Not causal live; offline insert separate.'}
(D/'post2-brightness-chaos-drives.json').write_text(json.dumps(out,separators=(',',':'))+'\n',encoding='utf-8');print('max',maxerr,'frames',len(live_low))
