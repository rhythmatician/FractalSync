"""Independently verify the sparse opening zoom nodes."""

import hashlib
import json
from pathlib import Path

DATA=Path(__file__).resolve().parents[2]/'docs/research/lateralus'


def main() -> None:
    score_bytes=(DATA/'choreography-snapshot.json').read_bytes()
    source_bytes=(DATA/'opening-camera-components.json').read_bytes()
    score,source=json.loads(score_bytes),json.loads(source_bytes)
    curve=json.loads((DATA/'intro-zoom-spline.json').read_bytes())
    assert curve['reference_sha256']==hashlib.sha256(score_bytes).hexdigest()
    assert curve['source_sha256']==hashlib.sha256(source_bytes).hexdigest()
    assert curve['fps']==score['fps']==source['fps']==60 and curve['interval']=='half_open'
    assert curve['interpolation']=='quintic_smoothstep' and len(curve['nodes'])==2
    assert all(node['velocity']==0 and node['acceleration']==0 for node in curve['nodes'])
    error=0.
    for i in range(curve['first_frame'],curve['first_frame']+curve['frame_count']):
        u=(i/60-curve['start_seconds'])/(curve['end_seconds']-curve['start_seconds'])
        w=u**3*(10+u*(-15+6*u))
        predicted=curve['start']+(curve['end']-curve['start'])*w
        error=max(error,abs(predicted-score['frames'][i][4]))
    assert error<1e-12,error
    print(json.dumps({'frames':curve['frame_count'],'max_absolute_zoom_error':error}))


if __name__=='__main__':
    main()
