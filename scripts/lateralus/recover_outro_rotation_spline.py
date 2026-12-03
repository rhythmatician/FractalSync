"""Recover the authored outro camera alignment as a two-node curve."""

import hashlib
import json
from pathlib import Path
import sys


def main() -> None:
    score_path, source_path, output_path = map(Path, sys.argv[1:4])
    score_bytes, source_bytes = score_path.read_bytes(), source_path.read_bytes()
    score, source = json.loads(score_bytes), json.loads(source_bytes)
    digest = hashlib.sha256(score_bytes).hexdigest()
    if score['fps'] != 60 or source['fps'] != 60 or source['reference_sha256'] != digest:
        raise ValueError('wrong score or source')
    align = source['rotation_alignment']
    start = align['start_seconds']
    duration = align['duration_seconds']
    first, stop = round(start*60), round((start+duration)*60)
    initial, final = align['start_radians'], align['target_radians']
    maximum = 0.
    for i in range(first, stop):
        u = (i/60-start)/duration
        weight = u*u*u*(10+u*(-15+6*u))
        value = initial+(final-initial)*weight
        maximum = max(maximum, abs(value-score['frames'][i][9]))
    if maximum > 1e-12:
        raise ValueError(f'approved rotation mismatch {maximum}')
    result = {'version':1,'reference_sha256':digest,'source_sha256':hashlib.sha256(source_bytes).hexdigest(),
              'source_file':source_path.name,'fps':60,'parameter':'camera_rotation',
              'space':'unwrapped_radians','interpolation':'quintic_smoothstep','interval':'half_open',
              'first_frame':first,'frame_count':stop-first,'start_seconds':start,'end_seconds':start+duration,
              'start':initial,'end':final,'start_velocity':0.,'end_velocity':0.,
              'start_acceleration':0.,'end_acceleration':0.,
              'nodes':[{'time_seconds':start,'value':initial,'velocity':0.,'acceleration':0.},
                       {'time_seconds':start+duration,'value':final,'velocity':0.,'acceleration':0.}],
              'verification':{'max_absolute_rotation_error':maximum},
              'dependency':'Start angle is inherited from earlier state. Target is vertical-axis equivalent selected nearest the inherited rotation; recompute if upstream angle or exit geometry changes.',
              'limitations':'Stored rehearsal camera rotation. The offline deep-zoom insert uses a distinct matched-export score and renderer.'}
    output_path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'frames':stop-first,'max_absolute_rotation_error':maximum}))


if __name__ == '__main__':
    main()
