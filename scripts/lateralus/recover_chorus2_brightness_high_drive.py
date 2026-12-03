"""Verify original Chorus 2 high-RMS brightness routing and Solo 1 release."""
from pathlib import Path
import hashlib,json,math
D=Path(__file__).resolve().parents[2]/'docs/research/lateralus';raw=Path('C:/Users/JeffHall/git/FractalSync/tmp/live-setlist/lateralus-full-bands.txt').read_bytes();sr=(D/'choreography-snapshot.json').read_bytes();rows=[[float(x) for x in l.split()] for l in raw.decode().splitlines()];sha=lambda b:hashlib.sha256(b).hexdigest()
def smooth(v):
 u=max(0.,min(1.,v));return u**3*(10+u*(-15+6*u))
first,last=math.ceil(231.02*60),math.ceil((247.93+.7)*60)-1;drive=[];files={};pieces=[]
for label in ['chorus2','solo1']:
 p=D/f'choreography-{label}-brightness-components.json';b=p.read_bytes();d=json.loads(b);files[p.name]=sha(b)
 if d['reference_sha256']!=sha(sr) or d['bands_sha256']!=sha(raw):raise ValueError('identity')
 pieces.append((round(d['start_seconds']*60),{x['id']:x['values'] for x in d['components']}))
err=0.
for i in range(first,last+1):
 t=i/60
 if i<pieces[1][0]:v=rows[i][2]*smooth((t-231.02)/.7);start,c=pieces[0];key='high_band'
 else:v=rows[i][2]*(1-smooth((t-247.93)/.7));start,c=pieces[1];key='outgoing_high'
 drive.append(v);err=max(err,abs(c[key][i-start]-.18*v))
if err>1e-12:raise ValueError(f'mismatch {err}')
out={'version':1,'reference_sha256':sha(sr),'bands_sha256':sha(raw),'fps':60,'first_frame':first,'end_frame_inclusive':last,'reference_gain':.18,'drive':drive,'component_sha256':files,'verification':{'max_error':err},'limitations':'Captured studio high RMS weighted by original Chorus 2 entrance and Solo 1 release; not live analysis. Offline insert separate.'}
(D/'chorus2-brightness-high-drive.json').write_text(json.dumps(out,separators=(',',':'))+'\n',encoding='utf-8');print(first,last,len(drive),err)
