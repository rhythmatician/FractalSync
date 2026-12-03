"""Build an exact, conservative frame coverage manifest for recovered c evidence.

Usage: python seed_coverage_manifest.py SCORE EVIDENCE_DIR OUTPUT
A mixed classification means at least one term is not fully source-separated;
separated terms can still be coupled, noncausal, or recorded, as noted.
"""
from pathlib import Path
import hashlib,json,sys
score_path,root,out=map(Path,sys.argv[1:])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8'))
score=load(score_path);fps=score['fps'];frames=score['frames'];score_hash=sha(score_path)
if fps!=60:raise ValueError('Expected 60 Hz studio score')
# Indices are exact frame boundaries, not assumptions that scene tags are cuts.
def f(x):return round(x*fps)
plan=[
(0,f(98.85),'opening','separated','Timed orbit and shore baseline with audio-detected crash cue; coupled radial/cyan/cymbal terms are traced.'),
(f(98.85),9160,'verse1-full','separated','Outgoing chorus and lobe/rest/release sources traced with coupling.'),
(9160,10198,'chorus1-full','separated','Prior counterfactuals traced through mini blend and time warp; empirical corrections are noncausal.'),
(10198,10248,'postchorus1-handoff','separated','Retimed outgoing/incoming low-band counterfactuals with coupling.'),
(10248,10721,'postchorus1','separated','Timed orbit and radial low-band response.'),
(10721,12213,'verse2-full','separated','Outgoing low, lobe requests, coupled limiter and audio-shaped rest bend are separately traced.'),
(12213,13862,'prechorus2','separated','Lobe, rest bend, release bass and nonlinear interactions are separately traced.'),
(13862,14876,'chorus2-full','separated','Outgoing lead-in and coupled radial/cyan/cymbal terms are traced.'),
(14876,16303,'solo1-full','separated','Outgoing chorus, timed solo anchor, cyan/magenta and low-band radius are traced.'),
(16303,17340,'postchorus2-full','separated','Prior generator and nonlinear edits replayed; Gaussian/tanh wobble is noncausal and source interactions are coupled.'),
(17340,22620,'bridge','separated','Timed bridge sources and separately traced historical held endpoints through Swing interpolation.'),
(22620,23940,'swing','separated','Anchor and low-band cyan with timed tame fade.'),
(23940,24318,'human-full','separated','Successful full history replayed with low/high counterfactuals and nonlinear interaction; retiming and endpoint fits are noncausal.'),
(24318,25920,'solo2-full','separated','Outgoing Human low/high and timed solo anchor, cyan/magenta and low-band radius are traced.'),
(25920,26340,'pitstop-full','separated','Prior solo and reactive inputs traced through both paths and limiter; advance and filtering are noncausal.'),
(26340,26580,'finale-entrance','separated','Retimed anchor and sawtooth use future studio samples.'),
(26580,28993,'finale','separated','Timed sawtooth and navigation from verified studio generator.'),
(28993,29981,'wind','separated','Nonlinear shore/audio terms and composited fixed spiral input; not independent gains.'),
(29981,31023,'fixed-spiral','separated','Full-weight fixed studio spiral track; no live Drive implied.'),
(31023,len(frames),'pinch-held','separated','Replayed generator terms and fixed spiral release; coupled weights retained.'),
]
paths={'pitstop':root/'pitstop-components.json','finale':root/'finale-components.json'}
for name in set(p[2] for p in plan):paths.setdefault(name,root/f'choreography-{name}-c-components.json')
cache={name:load(path) for name,path in paths.items()}
segments=[];prev=0;counts={'mixed':0,'separated':0};maximum=0.
for a,b,name,status,note in plan:
 if a!=prev or b<=a or b>len(frames):raise ValueError(f'Invalid boundary {name} {a}:{b}; previous {prev}')
 data=cache[name]
 if data['reference_sha256']!=score_hash:raise ValueError(f'Wrong score: {name}')
 if name in ('pitstop','finale'):
  first=data['first_frame'];rows=data['frames']
  def c_at(i):return complex(*rows[i-first]['final'])
 else:
  first=round(data['start_seconds']*fps);sig={s['id']:s['values'] for s in data['signals']};prefixes=[key[:-3] for key in sig if key.endswith('_re') and key[:-3]+'_im' in sig]
  if not prefixes:raise ValueError(f'No paired components: {name}')
  def c_at(i):return sum(complex(sig[p+'_re'][i-first],sig[p+'_im'][i-first]) for p in prefixes)
 if a<first:raise ValueError(f'Evidence begins too late: {name}')
 try: error=max(abs(c_at(i)-complex(*frames[i][:2])) for i in range(a,b))
 except IndexError as e:raise ValueError(f'Evidence ends too early: {name}') from e
 if error>2e-12:raise ValueError(f'Evidence mismatch {name}: {error}')
 maximum=max(maximum,error);counts[status]+=b-a;segments.append({'first_frame':a,'end_frame_exclusive':b,'start_seconds':a/fps,'end_seconds':b/fps,'frames':b-a,'classification':status,'evidence_file':str(paths[name].name),'evidence_sha256':sha(paths[name]),'max_seed_error':error,'note':note});prev=b
if prev!=len(frames):raise ValueError('Last frames not covered')
result={'reference_sha256':score_hash,'sample_rate_hz':fps,'total_frames':len(frames),'covered_frames':prev,'separated_frames':counts['separated'],'mixed_frames':counts['mixed'],'maximum_seed_error':maximum,'classification_caveat':'Conservative source attribution, not live replay, editability, perceptual validation or independence. Mixed intervals retain one or more unseparated or history-derived inputs. Separated intervals may have nonlinear coupling and recorded or offline sources.','segments':segments}
out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(f'{prev} frames; separated {counts["separated"]}; mixed {counts["mixed"]}; max seed error {maximum:.3g}')
