"""Verify the sparse source curves and their combined camera output."""

import hashlib
import json
from pathlib import Path

DATA=Path(__file__).resolve().parents[2]/'docs/research/lateralus'


def main() -> None:
    score_bytes=(DATA/'choreography-snapshot.json').read_bytes()
    source_bytes=(DATA/'swing-camera-target.json').read_bytes()
    score,source=json.loads(score_bytes),json.loads(source_bytes)
    asset=json.loads((DATA/'swing-center-envelopes.json').read_bytes())
    assert asset['reference_sha256']==hashlib.sha256(score_bytes).hexdigest()
    assert asset['source_sha256']==hashlib.sha256(source_bytes).hexdigest()
    assert asset['fixed_target']==source['fixed_target']
    assert asset['combination']=='fixed_target * entry * aim'
    for curve in asset['curves']:
        assert curve['interpolation']=='quintic_smoothstep'
        assert len(curve['nodes'])==2
        assert all(node['velocity']==0 and node['acceleration']==0 for node in curve['nodes'])
    maximum=0.
    for i in range(asset['first_frame'],asset['end_frame_exclusive']):
        weight=1.
        for curve in asset['curves']:
            u=min(1.,max(0.,(i/60-curve['start_seconds'])/(curve['end_seconds']-curve['start_seconds'])))
            weight*=u**3*(10+u*(-15+6*u))
        for axis in range(2):
            maximum=max(maximum,abs(asset['fixed_target'][axis]*weight-score['frames'][i][2+axis]))
    assert maximum<1e-12,maximum
    print(json.dumps({'frames':asset['end_frame_exclusive']-asset['first_frame'],'max_absolute_center_error':maximum}))


if __name__=='__main__':
    main()
