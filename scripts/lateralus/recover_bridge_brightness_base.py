"""Verify original bridge brightness base and its source-coefficient sensitivity."""
from pathlib import Path
import hashlib,json
D=Path(__file__).resolve().parents[2]/'docs/research/lateralus';sr=(D/'choreography-snapshot.json').read_bytes();raw=Path('C:/Users/JeffHall/git/FractalSync/tmp/live-setlist/lateralus-full-bands.txt').read_bytes();score=json.loads(sr);sha=lambda b:hashlib.sha256(b).hexdigest();target=score['frames'][22320][7];first,last=17340,22319;values=[];sens=[];files={};err=0.
def clamp(v):return max(0.,min(1.,v))
def s5(v):
 u=clamp(v);return u**3*(10+u*(-15+6*u))
def s7(v):
 u=clamp(v);return u**4*(35+u*(-84+u*(70-20*u)))
for label in ['bridge-quiet','bridge-hihats','bridge-guitar','bridge-vocals','bridge-kick']:
 p=D/f'choreography-{label}-brightness-components.json';b=p.read_bytes();d=json.loads(b);files[p.name]=sha(b)
 if d['reference_sha256']!=sha(sr) or d['bands_sha256']!=sha(raw):raise ValueError('identity')
 start=round(d['start_seconds']*60);c={x['id']:x['values'] for x in d['components']}
 for j in range(len(c['baseline'])):
  i=start+j
  if not first<=i<=last:continue
  t=i/60;ew=1-s7((t-289)/.5);xw=s7((t-371.5)/.5);factor=s5((t-289)/83)*s5((t-289)/.5);entry=(.56-.396)*ew;exit=(.64-.396)*xw;base=.396+entry+exit+(target-.396-entry-exit)*factor;expected=sum(c[k][j] for k in ['baseline','entry','exit','bridge_build']);err=max(err,abs(expected-base));values.append(base);sens.append((1-ew-xw)*(1-factor))
if len(values)!=last-first+1 or err>1e-12:raise ValueError(f'coverage {len(values)} error {err}')
out={'version':1,'reference_sha256':sha(sr),'bands_sha256':sha(raw),'fps':60,'first_frame':first,'end_frame_inclusive':last,'reference_base':.396,'reference_target':target,'sensitivity':sens,'component_sha256':files,'verification':{'frames':len(values),'base_max_error':err},'limitations':'Original analytic post-processing with future 372s studio target; keyed base changes are a source-time extension. Held/recorded audio drives remain separate; offline insert separate.'}
(D/'bridge-brightness-base-source.json').write_text(json.dumps(out,separators=(',',':'))+'\n',encoding='utf-8');print(len(values),err,min(sens),max(sens))
