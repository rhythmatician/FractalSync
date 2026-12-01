"""Compare original smooth7 brightness fits with adaptive quintic alternatives."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'docs/research/lateralus'
fit=json.loads((DATA/'choreography-brightness-base-fits.json').read_text())
artifacts=[json.loads(p.read_text()) for p in DATA.glob('choreography-*-brightness-components.json')]
for scene in fit['scenes']:
    matches=[a for a in artifacts if scene['start']-1e-8 <= a['start_seconds'] < scene['end']-1e-8]
    if len(matches)!=1:
        print(scene['name'],'missing/ambiguous component');continue
    a=matches[0]; data={c['id']:np.asarray(c['values']) for c in a['components']}
    y=sum(data[k] for k in scene['components']); t=a['start_seconds']+np.arange(len(y))/a['sample_rate_hz']
    # Source endpoints include protected hold/cut anchors. Sampling the scene
    # boundary itself uses the recorded value there, held beyond the last tick.
    required=sorted(set([scene['start'],scene['end']]+[v for pair in scene['holds'] for v in pair]+scene['cuts']))
    keys=[(x,float(np.interp(x,t,y))) for x in required]
    while True:
        times=np.asarray([p[0] for p in keys]); vals=np.asarray([p[1] for p in keys]); r=np.clip(np.searchsorted(times,t,side='right'),1,len(keys)-1); l=r-1
        u=np.clip((t-times[l])/(times[r]-times[l]),0,1); f=u**3*(10+u*(-15+6*u)); error=np.abs(vals[l]+(vals[r]-vals[l])*f-y)
        i=int(np.argmax(error)); max_error=float(error[i])
        if max_error<=fit['tolerance']+1e-12: break
        node=(float(t[i]),float(y[i]))
        if node[0] in times: raise ValueError(f"Cannot reduce error in {scene['name']}")
        keys.append(node);keys.sort()
    print(f"{scene['name']}: {len(scene['keyframes'])} -> {len(keys)}, max error {max_error:.6g}")
    # Only substitute source-exact curves. Approximate candidates remain an
    # audit result; they are not silently reclassified as original automation.
    if '--write-exact' in sys.argv and scene['name'] in {'Verse 1','Held chords'}:
        if max_error > 2e-12:
            raise ValueError(f"{scene['name']} is not source-exact")
        scene['keyframes']=[{'time':x,'value':v} for x,v in keys]
        scene['reference_keyframes']=[dict(node) for node in scene['keyframes']]
        scene['interpolation']='quintic'
        scene['reference_interpolation']='quintic'
        scene['max_error']=max_error
if '--write-exact' in sys.argv:
    (DATA/'choreography-brightness-base-fits.json').write_text(json.dumps(fit,separators=(',',':'))+'\n')
