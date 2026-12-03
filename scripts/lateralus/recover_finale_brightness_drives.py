"""Verify original finale brightness low and kick routing against captured contributions."""
from pathlib import Path
import hashlib,json,math
D=Path(__file__).resolve().parents[2]/'docs/research/lateralus'; bands=Path('C:/Users/JeffHall/git/FractalSync/tmp/live-setlist/lateralus-full-bands.txt').read_bytes();scorebytes=(D/'choreography-snapshot.json').read_bytes();score=json.loads(scorebytes); rows=[[float(x) for x in line.split()] for line in bands.decode().splitlines()];sha=lambda b:hashlib.sha256(b).hexdigest()
def smooth(t):
 u=max(0.,min(1.,t));return u*u*u*(10.+u*(-15.+6.*u))
body=0.;pulse=0.;attack=[]
for row in rows:
 body+=.09*(row[0]-body);pulse=max(max(0.,min(1.,(row[0]-body-.09)/.62)),.84*pulse);attack.append(pulse)
first,last=26340,30046;low=[];kick=[]
for i in range(first,last+1):
 t=i/60;entry=smooth((t-439)/.7);exit=1-smooth((t-499.68)/1.1);low.append(rows[i][0]*entry*exit);kick.append(attack[i]*smooth((t-439)/.45)*(1-smooth(t-(483.21-1)))*entry)
maxlow=maxkick=0.;files={}
for p in D.glob('choreography-finale-*-brightness-components.json'):
 raw=p.read_bytes();d=json.loads(raw);files[p.name]=sha(raw)
 if d['reference_sha256']!=sha(scorebytes) or d['bands_sha256']!=sha(bands):raise ValueError('identity mismatch')
 start=round(d['start_seconds']*60); c={x['id']:x['values'] for x in d['components']}
 for j in range(len(d['components'][0]['values'])):
  i=start+j
  if not(first<=i<=last):continue
  l=c.get('low_band',c.get('outgoing_low'))
  if l is not None:maxlow=max(maxlow,abs(l[j]-.1*low[i-first]))
  if 'kick_attack' in c:maxkick=max(maxkick,abs(c['kick_attack'][j]-.08*kick[i-first]))
if max(maxlow,maxkick)>1e-12:raise ValueError(f'component mismatch low={maxlow} kick={maxkick}')
out={'version':1,'reference_sha256':sha(scorebytes),'bands_sha256':sha(bands),'fps':60,'first_frame':first,'end_frame_inclusive':last,'reference_low_gain':.1,'reference_kick_gain':.08,'low_drive':low,'kick_drive':kick,'component_sha256':files,'verification':{'low_max_error':maxlow,'kick_max_error':maxkick},'limitations':'Recorded studio RMS and processed kick. Original cue weights and signal processing captured; not a causal live source. Offline render separate.'}
(D/'finale-brightness-drives.json').write_text(json.dumps(out,separators=(',',':'))+'\n',encoding='utf-8');print(len(low),maxlow,maxkick)
