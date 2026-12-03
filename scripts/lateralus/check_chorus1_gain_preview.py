"""Compare Rust gain edits with independent source-clock numerical reconstruction.

Requires the locally preserved studio three-column band file and a built preview
example. This checks control composition; it does not validate visual quality.
"""
from pathlib import Path
import json
import subprocess
import sys

import numpy as np

root = Path(__file__).resolve().parents[2]
score = json.loads((root / 'docs/research/lateralus/choreography-snapshot.json').read_text())
trace = json.loads((root / 'docs/research/lateralus/choreography-chorus1-source-trace.json').read_text())
band_text = Path(sys.argv[1]).read_text()
bands = np.loadtxt(sys.argv[1])[:, :3]
n = len(score['frames'])
plan = {'version': 1, 'reference_sha256': trace['reference_sha256'], 'bands_sha256': trace['bands_sha256'], 'scenes': []}
default = dict(approach_orbit=.00008*.44, approach_low=.00008*.42, approach_high=.00008*.32,
               mini_orbit=.00016*.44, mini_low=.00016*.42, mini_high=.00016*.32)
gains = {k: v * (1.7 if 'low' in k else .6 if 'high' in k else 1.25) for k, v in default.items()}
binary = Path(sys.argv[2])
def run(settings):
    payload = dict(automation=plan, score=score, bands=band_text, chorus1_gains=settings, chorus1_source_trace=trace)
    result = subprocess.run([str(binary)], input=json.dumps(payload), text=True, capture_output=True, check=True)
    return np.asarray(json.loads(result.stdout)['frames'])

before = run(default)
original = np.asarray(score['frames'])
if not np.array_equal(before, original):
    raise AssertionError('Default preview changed the recording')
actual = run(gains) - original
low = np.zeros(n); high = np.zeros(n)
for i in range(1,n):
    low[i] = low[i-1] + .1*(bands[i,0]-low[i-1])
    high[i] = high[i-1] + .1*(bands[i,2]-high[i-1])
def ease(x):
    u = np.clip(x, 0, 1)
    return u**4*(35+u*(-84+u*(70-20*u)))
idx=np.arange(trace['first_frame'],trace['first_frame']+len(trace['frames']))
t=idx/60; w=ease((t-155.84)/.8)*(1-ease((t-166.2)/.8)); orbit=np.exp(.58j*(t-155.84))
source=np.asarray([f['seed'] for f in trace['frames']]); base=source[:,0]+1j*source[:,1]
def delta(prefix, g):
    return w*(g[prefix+'_orbit']*orbit+g[prefix+'_low']*(low[idx]-.48)+1j*g[prefix+'_high']*(high[idx]-.34))
old=base+delta('mini',default); new=base+delta('mini',gains)
def prod(c):
    z=c.copy(); p=np.ones_like(c,dtype=complex)
    for _ in range(10): p*=2*z; z=z*z+c
    return p
c0=np.asarray([-.6942364732799464+.3690863564258329j]); p0=prod(c0)[0]
po=prod(old)/p0; pn=prod(new)/p0
zoom=np.asarray([f['zoom'] for f in trace['frames']]); attack=np.asarray([f['attack'] for f in trace['frames']])
camera=lambda p: zoom*np.exp(w*np.log(np.clip(np.abs(p),.9,1.1)))*(1+.045*attack*w)
src=np.zeros((n,4)); src[idx,0]=(new-old).real; src[idx,1]=(new-old).imag
src[idx,2]=camera(pn)-camera(po); src[idx,3]=w*(np.clip(np.angle(pn),-.12,.12)-np.clip(np.angle(po),-.12,.12))
ids=np.arange(9201,9351); ts=ids/60
dc=ease((ts-153.35)/.65)*((gains['approach_orbit']-default['approach_orbit'])*np.exp(.58j*(ts-155.84))+
    (gains['approach_low']-default['approach_low'])*(low[ids]-.48)+1j*(gains['approach_high']-default['approach_high'])*(high[ids]-.34))
src[ids,0]=dc.real; src[ids,1]=dc.imag
outids=np.arange(9201,10248); times=outids/60; sourceclock=np.where(times>=166.2,times-ease((times-166.2)/4.6),times)*60
expected=np.zeros((n,4))
for k in range(4): expected[outids,k]=np.interp(sourceclock,np.arange(n),src[:,k])
errors=np.max(np.abs(actual[:,[0,1,4,9]]-expected),axis=0)
other=np.max(np.abs(actual[:,[2,3,5,6,7,8]]))
print('Maximum Re(c), Im(c), zoom, rotation errors:',errors,'unchanged columns:',other)
if max(errors)>1e-10 or other!=0: raise AssertionError('Rust and independent source reconstruction differ')
