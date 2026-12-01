"""Verify original integral and boundary rates against the approved score."""

import hashlib
import json
from pathlib import Path

DATA=Path(__file__).resolve().parents[2]/'docs/research/lateralus'


def main() -> None:
    score_bytes=(DATA/'choreography-snapshot.json').read_bytes()
    source_bytes=(DATA/'human-palette-score.json').read_bytes()
    score,source=json.loads(score_bytes),json.loads(source_bytes)
    curve=json.loads((DATA/'human-phase-slowdown.json').read_bytes())
    assert curve['reference_sha256']==hashlib.sha256(score_bytes).hexdigest()
    assert curve['source_sha256']==hashlib.sha256(source_bytes).hexdigest()
    assert curve['fps']==score['fps']==source['fps']==60
    assert curve['interpolation']=='bernstein_degree_8' and len(curve['bernstein_coefficients'])==9
    left,right=curve['nodes']
    assert left['velocity']==.2 and right['velocity']==0.
    assert left['acceleration']==right['acceleration']==0.
    assert abs(curve['bernstein_coefficients'][0]-left['value'])<1e-12
    assert abs(curve['bernstein_coefficients'][-1]-right['value'])<1e-12
    error=0.
    for i in range(curve['first_frame'],curve['first_frame']+curve['frame_count']):
        u=(i/60-curve['start_seconds'])/(curve['end_seconds']-curve['start_seconds'])
        phase=left['value']+.6*(u-7*u**5+14*u**6-10*u**7+2.5*u**8)
        error=max(error,abs(phase-score['frames'][i][5]),abs(phase-source['phase'][i-source['phase_first_frame']]))
    assert error<1e-12,error
    print(json.dumps({'frames':curve['frame_count'],'max_absolute_phase_error':error}))


if __name__=='__main__':
    main()
