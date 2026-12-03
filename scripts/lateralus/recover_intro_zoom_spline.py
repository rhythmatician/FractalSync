"""Recover the generator's authored opening camera zoom curve."""

import hashlib
import json
from pathlib import Path
import sys


def main() -> None:
    score_path,source_path,output_path=map(Path,sys.argv[1:4])
    score_bytes,source_bytes=score_path.read_bytes(),source_path.read_bytes()
    score,source=json.loads(score_bytes),json.loads(source_bytes)
    digest=hashlib.sha256(score_bytes).hexdigest()
    if score['fps']!=60 or source['fps']!=60 or source['reference_sha256']!=digest:
        raise ValueError('wrong score or opening source')
    first,stop=0,30*60
    error=0.
    for i in range(first,stop):
        u=i/stop
        value=.72+.10*u*u*u*(10+u*(-15+6*u))
        error=max(error,abs(value-score['frames'][i][4]))
    if error>1e-12:
        raise ValueError(f'approved intro zoom mismatch {error}')
    result={'version':1,'reference_sha256':digest,'source_sha256':hashlib.sha256(source_bytes).hexdigest(),
            'source_file':source_path.name,'fps':60,'parameter':'camera_zoom','space':'linear_zoom',
            'first_frame':first,'frame_count':stop-first,'start_seconds':0.,'end_seconds':30.,
            'interval':'half_open','interpolation':'quintic_smoothstep','start':.72,'end':.82,
            'start_velocity':0.,'end_velocity':0.,'start_acceleration':0.,'end_acceleration':0.,
            'nodes':[{'time_seconds':0.,'value':.72,'velocity':0.,'acceleration':0.},
                     {'time_seconds':30.,'value':.82,'velocity':0.,'acceleration':0.}],
            'verification':{'max_absolute_zoom_error':error},
            'provenance':'Original generator 0.72 + 0.10 * smooth(elapsed/30); source-verified, not a fit.',
            'limitations':'Only the initial push-out is represented. The later guitar swell and audio signals are separate; browser renderer presentation may add independent effects.'}
    output_path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'frames':stop-first,'max_absolute_zoom_error':error}))


if __name__=='__main__':
    main()
