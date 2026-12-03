"""Recover the source-authored Chorus 2 to Solo 1 log-zoom transition."""

import hashlib
import json
import math
from pathlib import Path
import sys


def main() -> None:
    score_path,source_path,output_path=map(Path,sys.argv[1:4])
    score_bytes,source_bytes=score_path.read_bytes(),source_path.read_bytes()
    score,source=json.loads(score_bytes),json.loads(source_bytes)
    digest=hashlib.sha256(score_bytes).hexdigest()
    if score['fps']!=60 or source['fps']!=60 or source['reference_sha256']!=digest:
        raise ValueError('wrong score or source')
    start,duration=246.98,2.4
    end=start+duration
    first,stop=math.ceil(start*60),math.ceil(end*60)
    a,b=math.log(20.),math.log(3.4)
    error=0.
    for i in range(first,stop):
        u=(i/60-start)/duration
        w=u**4*(35+u*(-84+u*(70-20*u)))
        value=math.exp(a+(b-a)*w)
        error=max(error,abs(value-score['frames'][i][4]))
    if error>1e-12:
        raise ValueError(f'approved handoff mismatch {error}')
    result={'version':1,'reference_sha256':digest,'source_sha256':hashlib.sha256(source_bytes).hexdigest(),
            'source_file':source_path.name,'fps':60,'parameter':'camera_zoom','space':'natural_log_zoom',
            'first_frame':first,'frame_count':stop-first,'start_seconds':start,'end_seconds':end,'duration_seconds':duration,
            'interval':'half_open','interpolation':'septic_smoothstep','start':a,'end':b,
            'start_velocity':0.,'end_velocity':0.,'start_acceleration':0.,'end_acceleration':0.,
            'nodes':[{'time_seconds':start,'value':a,'velocity':0.,'acceleration':0.},
                     {'time_seconds':end,'value':b,'velocity':0.,'acceleration':0.}],
            'verification':{'max_absolute_linear_zoom_error':error},
            'provenance':'Original transition 20*(3.4/20)^septic_smoothstep((t-246.98)/2.4), source-verified.',
            'limitations':'Zoom only; camera center follows a separate tracked/recentered landmark and rotation uses recorded state. Later effects and the offline deep-zoom export remain separate.'}
    output_path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'frames':stop-first,'max_absolute_linear_zoom_error':error}))


if __name__=='__main__':
    main()
