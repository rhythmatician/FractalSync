"""Recover Swing entrance low-RMS brightness in original bridge release."""
from pathlib import Path
import hashlib,json,math
D=Path(__file__).resolve().parents[2]/'docs/research/lateralus';raw=Path('C:/Users/JeffHall/git/FractalSync/tmp/live-setlist/lateralus-full-bands.txt').read_bytes();sr=(D/'choreography-snapshot.json').read_bytes();rows=[[float(x) for x in l.split()] for l in raw.decode().splitlines()];sha=lambda b:hashlib.sha256(b).hexdigest();p=D/'choreography-swing-brightness-components.json';data=p.read_bytes();d=json.loads(data)
if d['reference_sha256']!=sha(sr) or d['bands_sha256']!=sha(raw):raise ValueError('identity')
c={x['id']:x['values'] for x in d['components']};first=round(d['start_seconds']*60);last=math.ceil((372+1.1)*60)-1
def smooth(v):
 u=max(0.,min(1.,v));return u**3*(10+u*(-15+6*u))
drive=[];err=0.
for i in range(first,last+1):
 t=i/60;v=rows[i][0]*(1-smooth((t-372)/1.1));drive.append(v);err=max(err,abs(c['outgoing_low'][i-first]-.126*v))
if err>1e-12:raise ValueError(f'mismatch {err}')
out={'version':1,'reference_sha256':sha(sr),'bands_sha256':sha(raw),'fps':60,'first_frame':first,'end_frame_inclusive':last,'reference_gain':.126,'drive':drive,'component_sha256':sha(data),'verification':{'max_error':err},'limitations':'Pinned studio low RMS, original live-low bridge release. Effective source gain .126 includes the generator output scaling. Not live inference; offline insert separate.'}
(D/'swing-brightness-low-drive.json').write_text(json.dumps(out,separators=(',',':'))+'\n',encoding='utf-8');print(first,last,len(drive),err)
