"""Capture the original browser gradient-cycle width as sparse source nodes."""

import hashlib
import json
from pathlib import Path
import sys


def ease(x: float) -> float:
    u=min(1.,max(0.,x))
    return u**4*(35+u*(-84+u*(70-20*u)))


def main() -> None:
    score_path,page_path,formula_path,output_path=map(Path,sys.argv[1:5])
    score_bytes,page_bytes,formula_bytes=(p.read_bytes() for p in (score_path,page_path,formula_path))
    score=json.loads(score_bytes)
    formula=formula_bytes.decode('utf8')
    required=['smoothHuman((t-395.5)/3.5)*(1-smoothHuman((t-400.95)/1.05))',
              '32*(1+8*humanPaletteAt(t))']
    if score['fps']!=60 or any(fragment not in formula for fragment in required):
        raise ValueError('gradient formula changed; re-audit source')
    if b'renderer.NCYCLE_DEFAULT=paletteCycleAt(t)' not in page_bytes:
        raise ValueError('rehearsal page no longer applies this formula')
    nodes=[{'time_seconds':395.5,'value':32.,'velocity':0.,'acceleration':0.},
           {'time_seconds':399.,'value':288.,'velocity':0.,'acceleration':0.},
           {'time_seconds':400.95,'value':288.,'velocity':0.,'acceleration':0.},
           {'time_seconds':402.,'value':32.,'velocity':0.,'acceleration':0.}]
    error=0.
    for i in range(len(score['frames'])):
        t=i/60
        original=32*(1+8*ease((t-395.5)/3.5)*(1-ease((t-400.95)/1.05)))
        if t<395.5:
            sparse=32.
        elif t<399.:
            sparse=32.+256.*ease((t-395.5)/3.5)
        elif t<400.95:
            sparse=288.
        elif t<402.:
            sparse=288.-256.*ease((t-400.95)/1.05)
        else:
            sparse=32.
        error=max(error,abs(sparse-original))
    if error>1e-10:
        raise ValueError(f'gradient width differs: {error}')
    result={'version':1,'reference_sha256':hashlib.sha256(score_bytes).hexdigest(),
            'page_sha256':hashlib.sha256(page_bytes).hexdigest(),
            'formula_sha256':hashlib.sha256(formula_bytes).hexdigest(),
            'fps':60,'parameter':'palette_cycle_width','space':'shader_ncycle',
            'interpolation':['septic_smoothstep','constant','septic_smoothstep'],
            'nodes':nodes,'outside_value':32.,'verification':{'frames':len(score['frames']),'max_absolute_error':error},
            'dependency':'Rehearsal shader samples sqrt(niter)/sqrt(ncycle), so actual wavelength relative to default is sqrt(ncycle/32), not ncycle/32.',
            'limitations':'Browser page automation only, separate from stored score phase/saturation and offline clip. Fixed studio timing is not live form tracking.'}
    output_path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result['verification']))


if __name__=='__main__':
    main()
