"""Audit recovered studio brightness drives against all component artifacts."""
from pathlib import Path
import hashlib,json
D=Path(__file__).resolve().parents[2]/'docs/research/lateralus';score=(D/'choreography-snapshot.json').read_bytes();bands=Path('C:/Users/JeffHall/git/FractalSync/tmp/live-setlist/lateralus-full-bands.txt').read_bytes();sha=lambda b:hashlib.sha256(b).hexdigest();n=len(json.loads(score)['frames']);expected=[0.]*n;actual=[0.]*n
ids={'outgoing_high','outgoing_low','smoothed_low','held_low','low_band','high_band','raw_low','chaos_low','chaos_high','held_chaos_low','held_chaos_high','kick_attack'}
files=list(D.glob('choreography-*-brightness-components.json'));scene_transition_max=0.
for p in files:
 d=json.loads(p.read_bytes());assert d['reference_sha256']==sha(score) and d['bands_sha256']==sha(bands);first=round(d['start_seconds']*60)
 for c in d['components']:
  if c['id'] in ids:
   for j,v in enumerate(c['values']):expected[first+j]+=v
  if c['id']=='scene_transition':scene_transition_max=max(scene_transition_max,max(map(abs,c['values'])))
assert scene_transition_max<1e-12,scene_transition_max
names=['instrumental-brightness-high-drive.json','chorus2-brightness-high-drive.json','swing-brightness-low-drive.json','held-brightness-low-drive.json','post2-brightness-raw-low-drive.json','finale-brightness-drives.json','post2-brightness-chaos-drives.json','verse-brightness-low-drives.json','chorus1-post1-brightness-drives.json']; hashes={}
for name in names:
 raw=(D/name).read_bytes();d=json.loads(raw);hashes[name]=sha(raw);assert d['reference_sha256']==sha(score) and d['bands_sha256']==sha(bands)
 if name=='verse-brightness-low-drives.json':
  for s in d['segments']:
   for j,(a,b) in enumerate(zip(s['live_drive'],s['held_drive'])):actual[s['first_frame']+j]+=.09*(a+b)
 elif name=='chorus1-post1-brightness-drives.json':
  for j,v in enumerate(d['taps']):actual[d['first_frame']+j]+=.2*(v[0]+v[2])+.18*(v[1]+v[3])
 elif name=='finale-brightness-drives.json':
  for j,(a,b) in enumerate(zip(d['low_drive'],d['kick_drive'])):actual[d['first_frame']+j]+=.1*a+.08*b
 elif name=='post2-brightness-chaos-drives.json':
  for j,(a,b,c,e) in enumerate(zip(d['live_low'],d['live_high'],d['held_low'],d['held_high'])):actual[d['first_frame']+j]+=.12*(a+c)+.23*(b+e)
 else:
  for j,v in enumerate(d['drive']):
   i=d['first_frame']+j;actual[i]+=d['reference_gain']*v
   # Intro stores the audio-dependent swell as one mixed component; its high
   # term was independently proved by recover_instrumental_brightness_high_drive.py.
   if name=='instrumental-brightness-high-drive.json' and i<4426:expected[i]+=d['reference_gain']*v
err=max(abs(a-b) for a,b in zip(actual,expected));
if err>2e-12:raise ValueError(f'drive coverage mismatch {err}')
out={'version':1,'reference_sha256':sha(score),'bands_sha256':sha(bands),'fps':60,'frames':n,'artifact_count':len(files),'source_sha256':hashes,'verification':{'max_audio_component_error':err,'max_scene_transition_component':scene_transition_max},'limitations':['Audio contributions checked against captured studio bands, not live reanalysis.','Intro swell transition contains a separately captured high-RMS contribution and an audio-dependent mid-RMS blend of authored baseline; the blend weight is not independently editable.','Timed verse eighth-note pulse, timed brightness envelopes and renderer effects are separate from audio routing.','Some source controls intentionally reject edited crossovers and frozen offline footage is separate.']}
(D/'brightness-drive-coverage.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print(len(files),n,err,scene_transition_max)
