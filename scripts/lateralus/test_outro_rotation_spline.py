"""Independently verify outro rotation alignment and its sparse nodes."""

import hashlib
import json
import math
from pathlib import Path

DATA = Path(__file__).resolve().parents[2]/'docs/research/lateralus'


def main() -> None:
    score_bytes=(DATA/'choreography-snapshot.json').read_bytes()
    source_bytes=(DATA/'outro-camera-components.json').read_bytes()
    score,source=json.loads(score_bytes),json.loads(source_bytes)
    spline=json.loads((DATA/'outro-rotation-spline.json').read_bytes())
    assert spline['reference_sha256']==hashlib.sha256(score_bytes).hexdigest()
    assert spline['source_sha256']==hashlib.sha256(source_bytes).hexdigest()
    assert spline['fps']==score['fps']==60 and spline['interval']=='half_open'
    assert spline['start']==source['rotation_alignment']['start_radians']
    vertical=math.pi/2
    target=vertical+round((spline['start']-vertical)/math.pi)*math.pi
    assert abs(spline['end']-target)<1e-12
    assert len(spline['nodes'])==2
    assert all(node['velocity']==0 and node['acceleration']==0 for node in spline['nodes'])
    error=0.
    for i in range(spline['first_frame'],spline['first_frame']+spline['frame_count']):
        u=(i/60-spline['start_seconds'])/(spline['end_seconds']-spline['start_seconds'])
        w=u**3*(10+u*(-15+6*u))
        predicted=spline['start']+(spline['end']-spline['start'])*w
        error=max(error,abs(predicted-score['frames'][i][9]))
    assert error<1e-12, error
    print(json.dumps({'frames':spline['frame_count'],'max_absolute_rotation_error':error,'vertical_target':'verified'}))


if __name__ == '__main__':
    main()
