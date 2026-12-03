"""Independently verify the source zoom curve and sparse log-space nodes."""

import hashlib
import json
import math
from pathlib import Path

DATA=Path(__file__).resolve().parents[2]/'docs/research/lateralus'


def main() -> None:
    score_bytes=(DATA/'choreography-snapshot.json').read_bytes()
    source_bytes=(DATA/'chorus2-solo-camera.json').read_bytes()
    score,source=json.loads(score_bytes),json.loads(source_bytes)
    curve=json.loads((DATA/'chorus2-handoff-zoom-spline.json').read_bytes())
    assert curve['reference_sha256']==hashlib.sha256(score_bytes).hexdigest()
    assert curve['source_sha256']==hashlib.sha256(source_bytes).hexdigest()
    assert curve['fps']==score['fps']==source['fps']==60 and curve['interval']=='half_open'
    assert curve['space']=='natural_log_zoom' and curve['interpolation']=='septic_smoothstep'
    assert len(curve['nodes'])==2 and all(n['velocity']==0 and n['acceleration']==0 for n in curve['nodes'])
    assert abs(math.exp(curve['start'])-20.)<1e-12 and abs(math.exp(curve['end'])-3.4)<1e-12
    error=0.
    for i in range(curve['first_frame'],curve['first_frame']+curve['frame_count']):
        u=(i/60-curve['start_seconds'])/curve['duration_seconds']
        w=u**4*(35+u*(-84+u*(70-20*u)))
        predicted=20.*(3.4/20.)**w
        error=max(error,abs(predicted-score['frames'][i][4]))
        assert abs(predicted-source['handoff']['zoom'][i-source['handoff']['first_frame']])<1e-12
    assert error<1e-12,error
    print(json.dumps({'frames':curve['frame_count'],'max_absolute_zoom_error':error}))


if __name__=='__main__':
    main()
