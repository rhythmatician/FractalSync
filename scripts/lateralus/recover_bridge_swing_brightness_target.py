"""Verify bridge build's future Swing low target dependency and sensitivity."""
from pathlib import Path
import hashlib,json
D=Path(__file__).resolve().parents[2]/'docs/research/lateralus';raw=Path('C:/Users/JeffHall/git/FractalSync/tmp/live-setlist/lateralus-full-bands.txt').read_bytes();sr=(D/'choreography-snapshot.json').read_bytes();score=json.loads(sr);rows=[[float(x) for x in l.split()] for l in raw.decode().splitlines()];sha=lambda b:hashlib.sha256(b).hexdigest()
def smooth(v):
 u=max(0.,min(1.,v));return u**3*(10+u*(-15+6*u))
target=score['frames'][22320][7];target_input=rows[22320][0];first,last=17340,22319;errors=[];filehash={}
for label in ['bridge-quiet','bridge-hihats','bridge-guitar','bridge-vocals','bridge-kick']:
 p=D/f'choreography-{label}-brightness-components.json';b=p.read_bytes();d=json.loads(b);filehash[p.name]=sha(b)
 if d['reference_sha256']!=sha(sr) or d['bands_sha256']!=sha(raw):raise ValueError('identity')
 start=round(d['start_seconds']*60);c={x['id']:x['values'] for x in d['components']}
 for j,build in enumerate(c['bridge_build']):
  i=start+j
  if not first<=i<=last:continue
  t=i/60;factor=smooth((t-289)/83)*smooth((t-289)/.5);expected=(target-.396-c['entry'][j]-c['exit'][j])*factor;errors.append(abs(build-expected))
swing=json.loads((D/'swing-brightness-low-drive.json').read_bytes());assert swing['first_frame']==22320 and abs(swing['drive'][0]-target_input)<1e-15 and swing['reference_gain']==.126
err=max(errors)
if len(errors)!=last-first+1 or err>1e-12:raise ValueError(f'coverage {len(errors)} error {err}')
out={'version':1,'reference_sha256':sha(sr),'bands_sha256':sha(raw),'fps':60,'first_frame':first,'end_frame_inclusive':last,'target_frame':22320,'target_low_input':target_input,'reference_gain':.126,'reference_target':target,'bridge_sensitivity':[target_input*smooth((i/60-289)/83)*smooth((i/60-289)/.5) for i in range(first,last+1)],'component_sha256':filehash,'swing_source_sha256':sha((D/'swing-brightness-low-drive.json').read_bytes()),'verification':{'frames':len(errors),'build_max_error':err},'limitations':'Future 372-second target is sampled from recorded studio bands, not causal live audio. Gain at the target source time alters the preceding timed bridge build; frozen offline export separate.'}
(D/'bridge-swing-brightness-target.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print(len(errors),err,target,target_input)
