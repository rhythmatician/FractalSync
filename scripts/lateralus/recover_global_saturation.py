"""Recover the stored-score Human saturation fall and return."""
import hashlib
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[2]/'docs/research/lateralus'
score_path=root/'choreography-snapshot.json'; evidence_path=root/'saturation-components.json'
score=json.loads(score_path.read_text());evidence=json.loads(evidence_path.read_text())
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
if digest(score_path)!=evidence['reference_sha256'] or score['fps']!=60:raise ValueError('Saturation source mismatch')
frames=np.asarray(score['frames']);segments=[]
for name,start,end,a,b in [('Human saturation fall',397.2,400.95,.78,0.),('Human saturation return',400.95,401.5,0.,.78)]:
    first=round(start*60);last=round(end*60);u=(np.arange(first,last)/60-start)/(end-start)
    values=a+(b-a)*u**4*(35+u*(-84+u*(70-20*u)))
    error=float(np.max(abs(values-frames[first:last,6])))
    if error>1e-12:raise ValueError(f'{name} mismatch {error}')
    nodes=[{'time':start,'value':a},{'time':end,'value':b}]
    segments.append({'name':name,'interpolation':'septic','keyframes':nodes,'reference_keyframes':[dict(x) for x in nodes],
        'max_sample_error':error,'sample_count':last-first,'source':'source-recovered stored-score saturation'})
result={'version':1,'reference_sha256':digest(score_path),'source_evidence_sha256':digest(evidence_path),'sample_rate_hz':60,'segments':segments,
        'limitation':'Rehearsal-page palette overlay and offline-render effects are separate.'}
(root/'global-saturation-splines.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
for s in segments:print(s['name'],s['sample_count'],'maximum error',s['max_sample_error'])
