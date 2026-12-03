"""Reconstruct original smoothed-low brightness routing with frozen source clocks."""
from pathlib import Path
import hashlib,json,math
D=Path(__file__).resolve().parents[2]/'docs/research/lateralus'; raw=Path('C:/Users/JeffHall/git/FractalSync/tmp/live-setlist/lateralus-full-bands.txt').read_bytes();sr=(D/'choreography-snapshot.json').read_bytes();rows=[[float(x) for x in l.split()] for l in raw.decode().splitlines()];sha=lambda b:hashlib.sha256(b).hexdigest();slow=[];state=0.
for r in rows:state+=.018*(r[0]-state);slow.append(state)
def smooth(v):
 u=max(0.,min(1.,v));return u**3*(10+u*(-15+6*u))
segments=[];files={};maxerr=0.
for suffix,verse,pre,lead,chorus in [('1',98.85,124.04,137.,152.66),('2',178.68,203.55,217.,231.02)]:
 labels=['verse'+suffix,'prechorus'+suffix,'leadin'+suffix,'chorus'+suffix];pieces=[]
 for label in labels:
  p=D/f'choreography-{label}-brightness-components.json';b=p.read_bytes();d=json.loads(b);files[p.name]=sha(b)
  if d['reference_sha256']!=sha(sr) or d['bands_sha256']!=sha(raw):raise ValueError('identity')
  pieces.append((round(d['start_seconds']*60),{x['id']:x['values'] for x in d['components']}))
 first=pieces[0][0];last=math.ceil((chorus+.7)*60)-1;live=[];held=[];held_clock=[]
 for i in range(first,last+1):
  t=i/60
  if i<pieces[1][0]:a=slow[i]*smooth((t-verse)/.7);b=0.;clock=t
  elif i<pieces[2][0]:
   w=smooth((t-pre)/.7);a=slow[i]*w;b=slow[round((pre-1e-7)*60)]*(1-w);clock=pre-1e-7
  elif i<pieces[3][0]:a=slow[i];b=0.;clock=t
  else:
   w=smooth((t-chorus)/.7);a=0.;b=slow[round((chorus-1e-7)*60)]*(1-w);clock=chorus-1e-7
  live.append(a);held.append(b);held_clock.append(clock)
  k=max(j for j,(start,_) in enumerate(pieces) if start<=i);start,c=pieces[k];idx=i-start;expected=sum(c.get(n,[0.]*len(c['baseline']))[idx] for n in ('smoothed_low','held_low'));maxerr=max(maxerr,abs(expected-.09*(a+b)))
 segments.append({'id':'verse'+suffix,'first_frame':first,'end_frame_inclusive':last,'live_drive':live,'held_drive':held,'held_clock':held_clock})
if maxerr>1e-12:raise ValueError(f'mismatch {maxerr}')
out={'version':1,'reference_sha256':sha(sr),'bands_sha256':sha(raw),'fps':60,'reference_gain':.09,'segments':segments,'component_sha256':files,'verification':{'max_error':maxerr},'limitations':'Pinned recorded studio low-band RMS, original one-pole state and cue-held source clocks; not live analysis. Offline insert separate.'}
(D/'verse-brightness-low-drives.json').write_text(json.dumps(out,separators=(',',':'))+'\n',encoding='utf-8');print('max',maxerr,[(s['id'],s['first_frame'],s['end_frame_inclusive']) for s in segments])
