"""Verify the edited post-chorus 2 c trajectory against its saved inputs.

Arguments: approved score, before-post-chorus-redo score, before-cardioid-run
score, and historical five-column studio band text. The blur is the original
offline Gaussian wobble extraction, not a causal audio feature.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

if len(sys.argv) != 5:
    raise SystemExit(__doc__)
approved, before_redo, before_run = [json.loads(Path(x).read_text(encoding='utf-8')) for x in sys.argv[1:4]]
features = np.loadtxt(sys.argv[4])
fps = approved['fps']
a = np.asarray(approved['frames'])
base = np.asarray(before_redo['frames'])
previous = np.asarray(before_run['frames'])
clock = np.arange(len(a)) / fps
if fps != 60 or any(len(v) != len(a) for v in (base, previous, features)):
    raise SystemExit('Input clocks differ')
low = np.zeros(len(a)); high = np.zeros(len(a))
for k in range(1, len(a)):
    low[k] = low[k - 1] + .16 * (features[k, 0] - low[k - 1])
    high[k] = high[k - 1] + .16 * (features[k, 2] - high[k - 1])
def ease(value):
    x = np.clip(value, 0, 1)
    return x**4 * (35 + x * (-84 + x * (70 - 20*x)))
def smooth(value):
    x = np.clip(value, 0, 1)
    return x**3 * (10 - 15*x + 6*x*x)
def boundary(theta, radius):
    lam = np.exp(1j*theta)
    deriv = .5j * (lam - lam*lam)
    normal = -1j * deriv / np.abs(deriv)
    return lam/2 - lam*lam/4 + np.minimum(radius - 1, .04 * np.asarray(theta)**2) * normal
expected = previous[:,0] + 1j*previous[:,1]
idx = np.flatnonzero((clock >= 273) & (clock < 280))
age = clock[idx] - 273
old = base[idx, 0] + 1j*base[idx, 1]
progress = np.clip(age/7, 0, 1)
launch = ease((age - 6.5)/1.7)
settle = ease((age - 12.8)/3.2)
real = -1.0 - .38*ease(progress)
imag = (.035 + .30*progress) * (np.clip(high[idx] - .37, -.6, 1) + .27*np.sin(age*3.3))
drift = real + 1j*imag
angle = 2.35 - 1.22*ease((age-8)/4) + .30*np.sin(age*.95) + .18*(high[idx]-.5)
radius = .249 + .055*(low[idx]-.5)
edge = -1 + radius*np.exp(1j*angle)
trajectory = drift + (edge-drift)*launch
trajectory += (old-trajectory)*settle
opening = ease(age/1.35)
expected[idx] = old + (trajectory-old)*opening
raw = previous[:,1]
noise = np.tanh((raw-gaussian_filter1d(raw,8))/.035)
radius_all = 1.012 + .004*noise
start_i, join_i, finish_i, cue_i = [round(t*fps) for t in (280,281.6,289-2/fps,289)]
angle0,angle1=math.pi-.12,.18
idx=np.arange(join_i,finish_i+1)
u=(idx/fps-281.6)/((289-2/fps)-281.6)
grid=np.linspace(angle0,angle1,10000)
points=boundary(grid,np.full_like(grid,1.008))
distance=np.r_[0,np.cumsum(np.abs(np.diff(points)))]
theta=np.interp(u**2.1*distance[-1],distance,grid)
expected[idx]=boundary(theta,radius_all[idx])
idx=np.arange(start_i,join_i)
w=smooth((idx/fps-280)/1.6)
target=boundary(angle0,radius_all[idx])
old=previous[idx,0]+1j*previous[idx,1]
expected[idx]=old+(target-old)*w
target=complex(*previous[round(290*fps),:2]); z=expected[finish_i]
for i in range(finish_i+1,cue_i+1):
    w=smooth((i-finish_i)/(cue_i-finish_i))
    expected[i]=z+(target-z)*w
expected[cue_i:round(290*fps)]=target
actual=a[:,0]+1j*a[:,1]
for start,end in [(273,280),(280,281.6),(281.6,289),(289,290)]:
    mask=(clock>=start)&(clock<end)
    error=np.max(np.abs(actual[mask]-expected[mask]))
    print(f'{start:g}-{end:g}: max complex c error {error:.3g}')
    if error > 2e-12:
        raise SystemExit('Mismatch')
print('Post-chorus and bridge entrance verified')
