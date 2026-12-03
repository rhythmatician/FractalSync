"""Recover instrumental chorus high-RMS brightness including audio-weighted swell."""
from pathlib import Path
import hashlib,json,math
D=Path(__file__).resolve().parents[2]/'docs/research/lateralus';raw=Path('C:/Users/JeffHall/git/FractalSync/tmp/live-setlist/lateralus-full-bands.txt').read_bytes();sr=(D/'choreography-snapshot.json').read_bytes();rows=[[float(x) for x in l.split()] for l in raw.decode().splitlines()];sha=lambda b:hashlib.sha256(b).hexdigest()
def smooth(v):
 u=max(0.,min(1.,v));return u**3*(10+u*(-15+6*u))
crash=next(i for i in range(73*60,75*60) if rows[i][2]>.38 and rows[i][0]>.48 and rows[i][2]-rows[i-3][2]>.12);first=round((crash/60-.62)*60);progress=[];acc=0.
for r in rows[first:crash]:acc+=.05+r[1]**2;progress.append(acc)
last=math.ceil((98.85+.7)*60)-1;drive=[];weight=[];files={};pieces=[]
for label in ['intro','instrumental-chorus','verse1']:
 p=D/f'choreography-{label}-brightness-components.json';b=p.read_bytes();d=json.loads(b);files[p.name]=sha(b)
 if d['reference_sha256']!=sha(sr) or d['bands_sha256']!=sha(raw):raise ValueError('identity')
 pieces.append((round(d['start_seconds']*60),{x['id']:x['values'] for x in d['components']}))
err=0.
for i in range(first,last+1):
 t=i/60
 if i<pieces[1][0]:
  w=smooth(progress[i-first]/progress[-1]);start,c=pieces[0];expected=c['swell_transition'][i-start];opening=.16*(1-smooth(t/30));model=(.65-.55-opening+.18*rows[i][2])*w
 elif i<pieces[2][0]:
  w=1.;start,c=pieces[1];expected=c['high_band'][i-start];model=.18*rows[i][2]
 else:
  w=1-smooth((t-98.85)/.7);start,c=pieces[2];expected=c['outgoing_high'][i-start];model=.18*rows[i][2]*w
 drive.append(rows[i][2]*w);weight.append(w);err=max(err,abs(expected-model))
if err>1e-12:raise ValueError(f'mismatch {err}')
out={'version':1,'reference_sha256':sha(sr),'bands_sha256':sha(raw),'fps':60,'first_frame':first,'end_frame_inclusive':last,'reference_gain':.18,'drive':drive,'swell_weight':weight,'crash_frame':crash,'component_sha256':files,'verification':{'max_error':err},'limitations':'Pinned studio high RMS; intro blend weight is derived from cumulative mid RMS and detected crash, preserved as captured historical signal. Not live inference. Offline insert separate.'}
(D/'instrumental-brightness-high-drive.json').write_text(json.dumps(out,separators=(',',':'))+'\n',encoding='utf-8');print(first,last,len(drive),crash,err)
