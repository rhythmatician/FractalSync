"""Reconstruct original verse brightness eighth-note pulse and frozen cue clocks."""
from pathlib import Path
import hashlib,json,math
D=Path(__file__).resolve().parents[2]/'docs/research/lateralus';raw=Path('C:/Users/JeffHall/git/FractalSync/tmp/live-setlist/lateralus-full-bands.txt').read_bytes();sr=(D/'choreography-snapshot.json').read_bytes();sha=lambda b:hashlib.sha256(b).hexdigest()
def smooth(v):
 u=max(0.,min(1.,v));return u**3*(10+u*(-15+6*u))
def pulse(t,origin):return (.5+.5*math.cos(math.tau*(t-origin)/.328))**5
segments=[];files={};maxerr=0.
for suffix,verse,pre in [('1',98.85,124.04),('2',178.68,203.55)]:
 pieces=[]
 for label in ['verse'+suffix,'prechorus'+suffix]:
  p=D/f'choreography-{label}-brightness-components.json';b=p.read_bytes();d=json.loads(b);files[p.name]=sha(b)
  if d['reference_sha256']!=sha(sr) or d['bands_sha256']!=sha(raw):raise ValueError('identity')
  pieces.append((round(d['start_seconds']*60),{x['id']:x['values'] for x in d['components']}))
 first=pieces[0][0];last=math.ceil((pre+.7)*60)-1;live=[];held=[];held_clock=[]
 for i in range(first,last+1):
  t=i/60
  if i<pieces[1][0]:a=pulse(t,verse)*smooth((t-verse)/.7);b=0.;clock=t
  else:w=smooth((t-pre)/.7);a=0.;clock=pre-1e-7;b=pulse(clock,verse)*(1-w)
  live.append(a);held.append(b);held_clock.append(clock)
  k=0 if i<pieces[1][0] else 1;start,c=pieces[k];idx=i-start;expected=c.get('eighth_pulse',c.get('held_eighth'))[idx];maxerr=max(maxerr,abs(expected-.18*(a+b)))
 segments.append({'id':'verse'+suffix,'first_frame':first,'end_frame_inclusive':last,'live_drive':live,'held_drive':held,'held_clock':held_clock})
if maxerr>1e-12:raise ValueError(f'mismatch {maxerr}')
out={'version':1,'reference_sha256':sha(sr),'bands_sha256':sha(raw),'fps':60,'reference_gain':.18,'segments':segments,'component_sha256':files,'verification':{'max_error':maxerr},'limitations':'Original timed eighth-note pulse and cue-held clock, not an audio RMS signal. Original studio score and offline insert remain separate.'}
(D/'verse-brightness-eighth-drives.json').write_text(json.dumps(out,separators=(',',':'))+'\n',encoding='utf-8');print('max',maxerr,[(s['id'],s['first_frame'],s['end_frame_inclusive']) for s in segments])
