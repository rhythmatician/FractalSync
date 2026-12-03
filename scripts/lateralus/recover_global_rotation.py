"""Recover the exact, source-bound outro camera alignment spline."""
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parents[2]/'docs/research/lateralus'
score_path=root/'choreography-snapshot.json'; source_path=root/'outro-rotation-spline.json'
digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
score=json.loads(score_path.read_text());source=json.loads(source_path.read_text())
if digest(score_path)!=source['reference_sha256'] or score['fps']!=source['fps']:raise ValueError('Rotation source mismatch')
first=source['first_frame'];count=source['frame_count'];fps=score['fps'];a=source['start'];b=source['end']
maximum=0.
for i in range(first,first+count):
    u=(i/fps-source['start_seconds'])/(source['end_seconds']-source['start_seconds']);w=u**3*(10+u*(-15+6*u))
    maximum=max(maximum,abs(a+(b-a)*w-score['frames'][i][9]))
if maximum>1e-12:raise ValueError(f'Rotation reconstruction mismatch: {maximum}')
nodes=[{'time':source['start_seconds'],'value':a},{'time':source['end_seconds'],'value':b}]
artifact={'version':1,'reference_sha256':digest(score_path),'source_evidence_sha256':digest(source_path),'sample_rate_hz':fps,
    'segments':[{'name':'Outro vertical camera alignment','interpolation':'quintic','keyframes':nodes,'reference_keyframes':[dict(x) for x in nodes],
                 'sample_count':count,'max_sample_error':maximum,'source':'original unwrapped camera alignment'}],
    'limitation':'The start angle is inherited and the endpoint is the selected vertical alignment. Camera and Julia position are separate.'}
(root/'global-rotation-splines.json').write_text(json.dumps(artifact,separators=(',',':'))+'\n')
print('Outro rotation:',count,'samples, max error',maximum)
