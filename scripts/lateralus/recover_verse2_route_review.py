"""Extract a read-only Verse 2 route review from original cues and replay.

Usage: python recover_verse2_route_review.py SCORE COMPONENTS PHRASES OVERRIDES ROUTES OUTPUT
The guide points are historical inputs to a metric course planner, not evaluated
path samples. Baseline samples include the original incoming scene blend.
"""
from pathlib import Path
import hashlib,json,math,sys
score_path,components_path,phrases_path,overrides_path,routes_path,output=map(Path,sys.argv[1:])
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
score=load(score_path); trace=load(components_path); phrases=load(phrases_path); overrides=load(overrides_path); routes=load(routes_path)
if trace['reference_sha256']!=sha(score_path) or score['fps']!=60 or trace['sample_rate_hz']!=60:raise ValueError('Wrong reference or sample clock')
signals={item['id']:item['values'] for item in trace['signals']}
need=['seed_base_re','seed_base_im','cyan_re','cyan_im','magenta_re','magenta_im','limiter_re','limiter_im']
if not all(k in signals for k in need):raise ValueError('Missing seed components')
count=len(signals['seed_base_re']); first=round(trace['start_seconds']*60)
if any(len(signals[k])!=count for k in need):raise ValueError('Mismatched component lengths')
error=max(abs(complex(*(sum(signals[f'{name}_{axis}'][j] for name in ['seed_base','cyan','magenta','limiter']) for axis in ['re','im']))-complex(*score['frames'][first+j][:2])) for j in range(count))
if error>2e-12:raise ValueError(f'Component reconstruction mismatch {error}')
rows=[]
for item in phrases:
 if item['track']!='studio' or item.get('syllables') not in (1,2,3,5,8,13):continue
 original=item['start_seconds']; onset=next((b for a,b in overrides if abs(a-original)<.001),original)
 rows.append({'onset':onset,'original_onset':original,'duration':item['end_seconds']-original,'period':item['syllables'],'section':item['section'],'status':item.get('status','unknown'),'basis':item.get('basis',''),'review_flag':item.get('review_flag','')})
rows.sort(key=lambda x:x['onset'])
def next_index(t):return next(i for i,r in enumerate(rows) if r['onset']>t)
rest_starts=(111.9,191.7,203.45);rest_indices={next_index(t):t for t in rest_starts}
presets={10866:108.4,18840:188.1,12979:129.56,13355:133.25,13575:135.43,20940:209.29,21306:212.39,21534:215.,10350:102.95,18320:182.65,18157:180.75}
transfers=[]
for i,(a,b) in enumerate(zip(rows,rows[1:])):
 onset,target=a['onset'],b['onset']
 if a['period']==b['period'] or not (178.68<=onset<217 and target<=217) or i+1 in rest_indices:continue
 depart=presets.get(round(target*100),max(target-.75,min(target,onset+a['duration'])))
 padding=max(0.,min(.10,(.328-(target-depart))/2))
 matches=[r for r in routes if {r['source'],r['destination']}=={a['period'],b['period']}]
 if not matches:raise ValueError(f'Missing original route {a["period"]} to {b["period"]}')
 route=min(matches,key=lambda x:x['route_metric_length']); points=route['points'] if route['source']==a['period'] else list(reversed(route['points']))
 # The generator performs planning on the upper sequence, then conjugates
 # the resulting seed when section 6/7 is evaluated.
 transfers.append({'from_period':a['period'],'to_period':b['period'],'start_seconds':depart-padding,'end_seconds':target+padding,'arrival_cue_seconds':target,'source_route_metric_length':route['route_metric_length'],'guide_points_conjugated':[[p[0],-p[1]] for p in points],'guide_caveat':'Original coarse guide points, not evaluated SteeringPath samples.'})
verse=[r for r in rows if r['section'] in ('verse_2','verse_2_continued')]
rest=[]
for index,start in rest_indices.items():
 if 178.68<=start<203.55:rest.append({'start_seconds':start,'arrival_seconds':rows[index]['onset'],'target_period':rows[index]['period'],'kind':'smoothly bent rest drift, not a geodesic'})
result={'reference_sha256':sha(score_path),'bands_sha256':trace['bands_sha256'],'source_bands_sha256':trace['source_bands_sha256'],'component_sha256':sha(components_path),'phrase_sha256':sha(phrases_path),'onset_override_sha256':sha(overrides_path),'geodesic_guides_sha256':sha(routes_path),'sample_rate_hz':60,'start_seconds':trace['start_seconds'],'end_seconds':trace['end_seconds'],'max_score_reconstruction_error':error,'baseline_source':'Exact saved replay with Verse 2 lobe response removed; includes outgoing scene contribution during the initial 0.7 seconds, which can depend on audio.','baseline_re':signals['seed_base_re'],'baseline_im':signals['seed_base_im'],'lyric_cues':verse,'transfers':[x for x in transfers if x['start_seconds']<trace['end_seconds']],'rest_drifts':rest,'guide_provenance':'The original generator chooses the shortest route by metric length, plans SteeringPath through its coarse points, then conjugates for Verse 2. The authoritative baseline is the saved 60 Hz replay, not interpolation through these guides.'}
output.write_text(json.dumps(result,separators=(',',':'))+'\n',encoding='utf-8')
print(f'{len(verse)} lyric candidates; {len(result["transfers"])} transfers; {len(rest)} rest drifts; {count} baseline samples; score error {error:.3g}')
