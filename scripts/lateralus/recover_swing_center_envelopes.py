"""Capture the two authored source envelopes of the Swing camera center."""

import hashlib
import json
from pathlib import Path
import sys


def ease(x: float) -> float:
    u=min(1.,max(0.,x))
    return u*u*u*(10+u*(-15+6*u))


def main() -> None:
    score_path, source_path, output_path=map(Path,sys.argv[1:4])
    score_bytes,source_bytes=score_path.read_bytes(),source_path.read_bytes()
    score,source=json.loads(score_bytes),json.loads(source_bytes)
    digest=hashlib.sha256(score_bytes).hexdigest()
    if score['fps']!=60 or source['fps']!=60 or source['reference_sha256']!=digest:
        raise ValueError('wrong score or camera source')
    target=source['fixed_target']
    curves=[{'id':'entry','start_seconds':372.,'end_seconds':373.1},
            {'id':'aim','start_seconds':372.35,'end_seconds':375.55}]
    for curve in curves:
        curve.update({'interpolation':'quintic_smoothstep','before':0.,'after':1.,
                      'nodes':[{'time_seconds':curve['start_seconds'],'value':0.,'velocity':0.,'acceleration':0.},
                               {'time_seconds':curve['end_seconds'],'value':1.,'velocity':0.,'acceleration':0.}]})
    first,stop=372*60,399*60
    error=0.
    for i in range(first,stop):
        t=i/60
        weight=1.
        for curve in curves:
            weight*=ease((t-curve['start_seconds'])/(curve['end_seconds']-curve['start_seconds']))
        for axis in range(2):
            error=max(error,abs(target[axis]*weight-score['frames'][i][2+axis]))
    if error>1e-12:
        raise ValueError(f'approved camera center mismatch: {error}')
    result={'version':1,'reference_sha256':digest,'source_sha256':hashlib.sha256(source_bytes).hexdigest(),
            'source_file':source_path.name,'fps':60,'parameter':'camera_center',
            'space':'julia_plane','first_frame':first,'end_frame_exclusive':stop,'interval':'half_open',
            'fixed_target':target,'curves':curves,'combination':'fixed_target * entry * aim',
            'verification':{'max_absolute_center_error':error},
            'limitations':'Two interacting source curves, not a single spline through final center. This target is timed/fixed for this recorded passage; it is not a dynamic landmark tracker. Later Human tracking is separate.'}
    output_path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'frames':stop-first,'max_absolute_center_error':error}))


if __name__=='__main__':
    main()
