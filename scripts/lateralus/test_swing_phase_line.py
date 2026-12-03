"""Verify sparse Swing phase nodes and recorded phase source independently."""

import hashlib
import json
from pathlib import Path

DATA=Path(__file__).resolve().parents[2]/'docs/research/lateralus'


def main() -> None:
    score_bytes=(DATA/'choreography-snapshot.json').read_bytes()
    source_bytes=(DATA/'swing-phase-components.json').read_bytes()
    score,source=json.loads(score_bytes),json.loads(source_bytes)
    line=json.loads((DATA/'swing-phase-line.json').read_bytes())
    assert line['reference_sha256']==hashlib.sha256(score_bytes).hexdigest()
    assert line['source_sha256']==hashlib.sha256(source_bytes).hexdigest()
    assert line['fps']==score['fps']==source['fps']==60 and line['interval']=='half_open'
    assert line['interpolation']=='linear' and len(line['nodes'])==2
    left,right=line['nodes']
    rate=(right['value']-left['value'])/(right['time_seconds']-left['time_seconds'])
    assert abs(rate-line['velocity_cycles_per_second'])<1e-14
    error=0.
    for i in range(line['first_frame'],line['first_frame']+line['frame_count']):
        value=left['value']+rate*(i/60-left['time_seconds'])
        error=max(error,abs(value-score['frames'][i][5]),abs(value-source['phase'][i-source['first_frame']]))
    assert error<1e-12,error
    print(json.dumps({'frames':line['frame_count'],'max_absolute_phase_error':error,'rate_cycles_per_second':rate}))


if __name__=='__main__':
    main()
