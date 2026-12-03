"""Audit a continuous whole-bridge brightness fit without cue boundary nodes."""
import bisect
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline

root=Path(__file__).resolve().parents[2]/'docs/research/lateralus'
fit=json.loads((root/'choreography-brightness-base-fits.json').read_text())
parts=[json.loads(p.read_text()) for p in root.glob('choreography-*-brightness-components.json')]
samples={}
for scene in fit['scenes']:
    if scene['end']<=289.5 or scene['start']>=400.95:continue
    matches=[a for a in parts if scene['start']-1e-8<=a['start_seconds']<scene['end']-1e-8]
    if len(matches)!=1: raise ValueError(scene['name'])
    part=matches[0]; components={x['id']:np.asarray(x['values']) for x in part['components']}
    values=sum(components[x] for x in scene['components']); first=round(part['start_seconds']*60)
    for i,value in enumerate(values):samples[first+i]=float(value)
indexes=np.arange(round(289.5*60),round(400.95*60));times=indexes/60
ys=np.asarray([samples[i] for i in indexes]); anchors=[289.5,372,373.1,397.2,400.0,400.93333333333334,400.95]
for tol in (.001,.003,.005,.01):
    keys=[(t,float(np.interp(t,times,ys))) for t in anchors]
    while True:
        kt=np.array([k[0] for k in keys]);ky=np.array([k[1] for k in keys]);r=np.clip(np.searchsorted(kt,times,side='right'),1,len(keys)-1);l=r-1
        u=np.clip((times-kt[l])/(kt[r]-kt[l]),0,1);e=u**3*(10+u*(-15+6*u));err=np.abs(ky[l]+(ky[r]-ky[l])*e-ys);i=int(np.argmax(err))
        if err[i]<=tol:break
        if times[i] in kt:raise ValueError('Duplicate anchor')
        bisect.insort(keys,(float(times[i]),float(ys[i])))
    print('tolerance',tol,'nodes',len(keys),'actual max',float(err.max()),'times',[round(x[0],3) for x in keys])
print('Natural cubic candidates (C2 at internal nodes):')
for tol in (.001,.003,.005,.01):
    keys=[(t,float(np.interp(t,times,ys))) for t in anchors]
    while True:
        kt=np.array([k[0] for k in keys]);ky=np.array([k[1] for k in keys]);curve=CubicSpline(kt,ky,bc_type='natural');err=np.abs(curve(times)-ys);i=int(np.argmax(err))
        if err[i]<=tol:break
        if times[i] in kt:raise ValueError('Duplicate cubic anchor')
        bisect.insort(keys,(float(times[i]),float(ys[i])))
    print('tolerance',tol,'nodes',len(keys),'actual max',float(err.max()),'times',[round(x[0],3) for x in keys])
