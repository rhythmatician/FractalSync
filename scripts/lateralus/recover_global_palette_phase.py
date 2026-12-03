"""Recover the exact unwrapped Swing palette-phase ramp."""
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parents[2]/'docs/research/lateralus'
score_path=root/'choreography-snapshot.json';source_path=root/'swing-phase-line.json'
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
score=json.loads(score_path.read_text());source=json.loads(source_path.read_text())
if source['reference_sha256']!=digest(score_path) or source['fps']!=score['fps']:raise ValueError('Source mismatch')
first=source['first_frame'];count=source['frame_count'];fps=source['fps'];a,b=source['nodes'];error=0.
for i in range(first,first+count):
    t=i/fps;u=(t-a['time_seconds'])/(b['time_seconds']-a['time_seconds'])
    error=max(error,abs(a['value']+(b['value']-a['value'])*u-score['frames'][i][5]))
if error>1e-12:raise ValueError(f'Swing phase mismatch {error}')
nodes=[{'time':a['time_seconds'],'value':a['value']},{'time':b['time_seconds'],'value':b['value']}]
result={'version':1,'reference_sha256':digest(score_path),'source_evidence_sha256':digest(source_path),'sample_rate_hz':fps,
        'segments':[{'name':'Swing palette phase','interpolation':'linear','keyframes':nodes,'reference_keyframes':[dict(n) for n in nodes],
                     'sample_count':count,'max_sample_error':error,'source':'unwrapped stored studio phase; 0.2 cycles per second'}],
        'limitation':'Earlier bridge anchor, later slowdown, page color/stretch processing and offline insert remain separate.'}
(root/'global-palette-phase-splines.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
print('Swing palette phase:',count,'frames, maximum error',error)
