"""Verify original held-chord brightness fade of both base and low RMS."""
from pathlib import Path
import hashlib,json
D=Path(__file__).resolve().parents[2]/'docs/research/lateralus';raw=Path('C:/Users/JeffHall/git/FractalSync/tmp/live-setlist/lateralus-full-bands.txt').read_bytes();sr=(D/'choreography-snapshot.json').read_bytes();rows=[[float(x) for x in l.split()] for l in raw.decode().splitlines()];sha=lambda b:hashlib.sha256(b).hexdigest();p=D/'choreography-held-chords-brightness-components.json';data=p.read_bytes();d=json.loads(data)
if d['reference_sha256']!=sha(sr) or d['bands_sha256']!=sha(raw):raise ValueError('identity')
c={x['id']:x['values'] for x in d['components']};first,last=557*60,len(rows)-1;component_first=round(d['start_seconds']*60)
def smooth(v):
 u=max(0.,min(1.,v));return u**3*(10+u*(-15+6*u))
inputs=[];err=0.
for i in range(first,last+1):
 t=i/60;u=smooth((t-557)/7.1);low=rows[i][0];atten=1-.55*u;j=i-component_first;err=max(err,abs(c['baseline'][j]-.48*atten),abs(c['low_band'][j]-.31*low*atten));inputs.append([u,low])
if err>1e-12:raise ValueError(f'mismatch {err}')
out={'version':1,'reference_sha256':sha(sr),'bands_sha256':sha(raw),'fps':60,'first_frame':first,'end_frame_inclusive':last,'reference_depth':.55,'reference_baseline':.48,'reference_low_gain':.31,'inputs':inputs,'component_sha256':sha(data),'verification':{'max_error':err},'limitations':'Original timed depth affects both baseline and studio low-RMS contribution; source recorded, not live analysis. Separate frozen offline insert.'}
(D/'held-brightness-fade-inputs.json').write_text(json.dumps(out,separators=(',',':'))+'\n',encoding='utf-8');print(first,last,len(inputs),err)
