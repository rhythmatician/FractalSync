"""Recover two cross-cue brightness segments from the audited source curves."""
import hashlib
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[2]/'docs/research/lateralus'
score_path=root/'choreography-snapshot.json'
fit=json.loads((root/'choreography-brightness-base-fits.json').read_text())
parts=[json.loads(p.read_text()) for p in root.glob('choreography-*-brightness-components.json')]
samples={}
for scene in fit['scenes']:
    if scene['end']<=289.5 or scene['start']>=400.95: continue
    matches=[a for a in parts if scene['start']-1e-8<=a['start_seconds']<scene['end']-1e-8]
    if len(matches)!=1: raise ValueError(scene['name'])
    part=matches[0]; data={x['id']:np.asarray(x['values']) for x in part['components']}
    values=sum(data[x] for x in scene['components']);first=round(part['start_seconds']*60)
    samples.update({first+i:float(v) for i,v in enumerate(values)})
segments=[]
for name,start,end,kind,limit in [('Bridge brightness build',289.5,371.7,'quintic',.001),('Human brightness rise',398.0,400.0,'quadratic_out',1e-12)]:
    first=round(start*60);last=round(end*60);a=samples[first];b=samples[last]
    u=np.arange(last-first)/(last-first)
    weight=u**3*(10+u*(-15+6*u)) if kind=='quintic' else u*(2-u)
    error=float(np.max(np.abs(a+(b-a)*weight-np.asarray([samples[i] for i in range(first,last)]))))
    if error>limit:raise ValueError(f'{name} exceeds error threshold: {error}')
    nodes=[{'time':start,'value':a},{'time':end,'value':b}]
    segments.append({'name':name,'interpolation':kind,'keyframes':nodes,'reference_keyframes':[dict(x) for x in nodes],
        'max_sample_error':error,'sample_count':last-first,'source':'audited authored brightness components; audio-dependent remainder remains recorded'})
artifact={'version':1,'reference_sha256':hashlib.sha256(score_path.read_bytes()).hexdigest(),'bands_sha256':fit['bands_sha256'],
          'sample_rate_hz':60,'segments':segments,'limitation':'Separate recorded transitions outside the segment intervals remain unchanged.'}
(root/'global-brightness-splines.json').write_text(json.dumps(artifact,separators=(',',':'))+'\n')
for item in segments: print(item['name'],item['sample_count'],'samples, maximum error',item['max_sample_error'])
