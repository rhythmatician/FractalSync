"""Recover Human's integrated-septic phase as an exact degree-8 curve."""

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
        raise ValueError('wrong score or Human phase source')
    start,end=396.,399.
    first,stop=round(start*60),round(end*60)
    phase0=source['phase'][first-source['phase_first_frame']]
    # Original phase = phase0 + .6*(u - 7u^5 + 14u^6 - 10u^7 + 2.5u^8).
    power=[phase0,.6,0.,0.,0.,-4.2,8.4,-6.,1.5]
    bernstein=[sum(power[j]*math.comb(k,j)/math.comb(8,j) for j in range(k+1)) for k in range(9)]
    error=0.
    for i in range(first,stop):
        u=(i/60-start)/(end-start)
        values=bernstein.copy()
        for n in range(8,0,-1):
            for k in range(n):
                values[k]=values[k]*(1-u)+values[k+1]*u
        error=max(error,abs(values[0]-score['frames'][i][5]))
    if error>1e-12:
        raise ValueError(f'Human phase mismatch {error}')
    result={'version':1,'reference_sha256':digest,'source_sha256':hashlib.sha256(source_bytes).hexdigest(),
            'source_file':source_path.name,'fps':60,'parameter':'palette_phase',
            'space':'unwrapped_cycles','interpolation':'bernstein_degree_8','interval':'half_open',
            'first_frame':first,'frame_count':stop-first,'start_seconds':start,'end_seconds':end,
            'bernstein_coefficients':bernstein,'power_coefficients_normalized_time':power,
            'nodes':[{'time_seconds':start,'value':phase0,'velocity':.2,'acceleration':0.},
                     {'time_seconds':end,'value':phase0+.3,'velocity':0.,'acceleration':0.}],
            'verification':{'max_absolute_phase_error':error},
            'provenance':'Historical command 39753 integrates 0.2 cycles/s times a septic slowdown over three seconds.',
            'limitations':'Degree-8 phase is the integral of the authored rate, not a quintic approximation. Initial phase inherits the Swing studio anchor; page hue/stretch overlay and following fill phase remain separate.'}
    output_path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'frames':stop-first,'max_absolute_phase_error':error}))


if __name__=='__main__':
    main()
