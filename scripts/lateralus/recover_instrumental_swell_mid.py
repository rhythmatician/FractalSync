"""Recover the original audio-normalized instrumental swell blend inputs."""
from pathlib import Path
import hashlib,json
D=Path(__file__).resolve().parents[2]/'docs/research/lateralus';raw=Path('C:/Users/JeffHall/git/FractalSync/tmp/live-setlist/lateralus-full-bands.txt').read_bytes();sr=(D/'choreography-snapshot.json').read_bytes();rows=[[float(x) for x in l.split()] for l in raw.decode().splitlines()];sha=lambda b:hashlib.sha256(b).hexdigest();p=D/'choreography-intro-brightness-components.json';data=p.read_bytes();d=json.loads(data)
if d['reference_sha256']!=sha(sr) or d['bands_sha256']!=sha(raw):raise ValueError('identity')
c={x['id']:x['values'] for x in d['components']};crash=next(i for i in range(73*60,75*60) if rows[i][2]>.38 and rows[i][0]>.48 and rows[i][2]-rows[i-3][2]>.12);first=round((crash/60-.62)*60);last=crash-1
items=[];total=sum(.05+rows[i][1]**2 for i in range(first,crash));acc=0.;err=0.
def smooth(v):
 u=max(0.,min(1.,v));return u**3*(10+u*(-15+6*u))
for i in range(first,crash):
 t=i/60;mid2=rows[i][1]**2;high=rows[i][2];opening=.16*(1-smooth(t/30));base=.65-.55-opening;acc+=.05+mid2;w=smooth(acc/total);model=(base+.18*high)*w;err=max(err,abs(c['swell_transition'][i]-model));items.append([mid2,high,base,w])
if err>1e-12:raise ValueError(f'mismatch {err}')
out={'version':1,'reference_sha256':sha(sr),'bands_sha256':sha(raw),'fps':60,'first_frame':first,'end_frame_inclusive':last,'crash_frame':crash,'floor':.05,'reference_mid_gain':1.,'reference_high_gain':.18,'inputs':items,'component_sha256':sha(data),'verification':{'max_error':err},'limitations':'Normalized over the complete studio swell up to the future detected crash; edits are noncausal. Both authored-baseline and high-RMS portions follow the recomputed weight. Offline insert separate.'}
(D/'instrumental-swell-mid-inputs.json').write_text(json.dumps(out,separators=(',',':'))+'\n',encoding='utf-8');print(first,last,crash,len(items),err)
