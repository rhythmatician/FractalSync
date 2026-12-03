"""Recover the sustained linear portion of Swing's source phase."""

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
        raise ValueError('wrong score or Swing phase source')
    start,end=373.5,396.
    first,stop=round(start*60),round(end*60)
    anchor=source['anchor_phase']
    rate=.2
    start_value=anchor+rate*(start-372.)
    end_value=anchor+rate*(end-372.)
    error=0.
    for i in range(first,stop):
        value=anchor+rate*(i/60-372.)
        sourced=source['phase'][i-source['first_frame']]
        error=max(error,abs(value-score['frames'][i][5]),abs(value-sourced))
    if error>1e-12:
        raise ValueError(f'Swing phase mismatch {error}')
    result={'version':1,'reference_sha256':digest,'source_sha256':hashlib.sha256(source_bytes).hexdigest(),
            'source_file':source_path.name,'fps':60,'parameter':'palette_phase',
            'space':'unwrapped_cycles','interpolation':'linear','interval':'half_open',
            'first_frame':first,'frame_count':stop-first,'start_seconds':start,'end_seconds':end,
            'nodes':[{'time_seconds':start,'value':start_value},{'time_seconds':end,'value':end_value}],
            'velocity_cycles_per_second':rate,'acceleration_cycles_per_second_squared':0.,
            'verification':{'max_absolute_phase_error':error},
            'dependency':'Phase anchor comes from the earlier frozen bridge studio mid-band state; a separate 1.5 s entrance envelope precedes this segment and an integrated slowdown follows it.',
            'limitations':'Stored phase only. Browser color/stretch processing and offline clip are separate; this timed studio phase is not CycleBank or live inference.'}
    output_path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'frames':stop-first,'max_absolute_phase_error':error}))


if __name__=='__main__':
    main()
