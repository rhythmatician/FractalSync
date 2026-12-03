"""Verify Post2 incoming raw-low brightness drive and original takeover."""
from pathlib import Path
import hashlib,json,math
D=Path(__file__).resolve().parents[2]/'docs/research/lateralus';raw=Path('C:/Users/JeffHall/git/FractalSync/tmp/live-setlist/lateralus-full-bands.txt').read_bytes();sr=(D/'choreography-snapshot.json').read_bytes();rows=[[float(x) for x in l.split()] for l in raw.decode().splitlines()];sha=lambda b:hashlib.sha256(b).hexdigest();p=D/'choreography-postchorus2-brightness-components.json';data=p.read_bytes();d=json.loads(data)
if d['reference_sha256']!=sha(sr) or d['bands_sha256']!=sha(raw):raise ValueError('identity')
c={x['id']:x['values'] for x in d['components']};first=round(d['start_seconds']*60);last=17159
def smooth(v):
 u=max(0.,min(1.,v));return u**3*(10+u*(-15+6*u))
def ease(v):
 u=max(0.,min(1.,v));return u**4*(35+u*(-84+u*(70-20*u)))
drive=[];err=0.
for i in range(first,last+1):
 t=i/60;w0=ease((t-273)/1.35)*(1-ease((t-285.8)/3.2));w1=ease(t-285);w=w0+(1-w0)*w1;v=rows[i][0]*smooth((t-271.71)/.7)*(1-w);drive.append(v);err=max(err,abs(c['raw_low'][i-first]-.2*v))
if err>1e-12:raise ValueError(f'mismatch {err}')
out={'version':1,'reference_sha256':sha(sr),'bands_sha256':sha(raw),'fps':60,'first_frame':first,'end_frame_inclusive':last,'reference_gain':.2,'drive':drive,'component_sha256':sha(data),'verification':{'max_error':err},'limitations':'Pinned original studio raw-low RMS weighted by Post2 entry and chaos takeover; filtered chaos drives are separate. Not live inference; offline insert separate.'}
(D/'post2-brightness-raw-low-drive.json').write_text(json.dumps(out,separators=(',',':'))+'\n',encoding='utf-8');print(first,last,len(drive),err)
