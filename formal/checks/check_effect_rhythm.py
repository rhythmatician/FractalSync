"""Offline reference experiment for FractalSync #264; not runtime authority.
Run with NumPy, SciPy, Matplotlib and optionally Pillow: python check_effect_rhythm.py --out DIR --stimuli
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.signal import find_peaks

SCALES = (-0.01, -0.035, -0.08, -0.16, -0.32, -0.60, 0.12)
ANGLES = np.linspace(np.pi/3, np.pi, 241)
RAY_ANGLES = np.pi*np.array([2/5, 1/2, 2/3, 4/5, 1.0])
RAY_SCALES = np.linspace(-0.60, 0.02, 621)
CONFIGS = ((48, 96), (96, 192))
EXTENT = 1.7
ANCHORS = (16, 68, 120, 172)
GAP = 12


def parameter(s, t):
    m = np.exp(-np.asarray(s)-1j*np.asarray(t))
    if not np.all(m.real < 1):
        raise ValueError('outside marked multiplier half-plane')
    return m*(2-m)/4


def attracting_period(c, burn=8192, pmax=32):
    """Numerical evidence: 0 escaped, -1 unresolved, positive least candidate."""
    c = np.asarray(c, dtype=complex)
    z = np.zeros_like(c)
    escaped = np.zeros(c.shape, dtype=bool)
    tail = []
    for i in range(burn+2*pmax+1):
        z[~escaped] = z[~escaped]**2+c[~escaped]
        escaped |= np.abs(z)>2
        if i >= burn:
            tail.append(z.copy())
    tail = np.array(tail)
    p = np.full(c.shape, -1, dtype=int)
    p[escaped] = 0
    # Never promote a weakly attracting least recurrence to a higher multiple.
    undecided = ~escaped
    for k in range(1, pmax+1):
        with np.errstate(divide='ignore'):
            gain = np.sum(np.log(np.abs(2*tail[-k:])), axis=0)
        residual = np.max(np.abs(tail[k:]-tail[:-k]), axis=0)
        candidate = undecided & (residual < 1e-9)
        p[candidate & (gain < np.log(0.99))] = k
        undecided &= ~candidate
    return p


def render(c, n, cap):
    x = (np.arange(n)+0.5)*2*EXTENT/n-EXTENT
    z = x[None,:]+1j*x[:,None]
    live = np.ones(z.shape, dtype=bool)
    image = np.ones(z.shape, dtype=np.float32)
    for k in range(cap):
        z[live] = z[live]**2+c
        gone = live&(np.abs(z)>4)
        smooth = k+2-np.log2(np.log(np.abs(z[gone])))
        image[gone] = 1-np.exp(-np.maximum(smooth,0)/12)
        live[gone] = False
        if not live.any():
            break
    return image


def log_polar(images):
    n = images.shape[-1]
    rad = np.exp(np.linspace(np.log(0.08),np.log(1.35),48))
    a = np.arange(96)*2*np.pi/96
    x = rad[:,None]*np.cos(a)[None,:]
    y = rad[:,None]*np.sin(a)[None,:]
    scale = n/(2*EXTENT)
    coords = np.array([y*scale+(n-1)/2,x*scale+(n-1)/2])
    return np.array([map_coordinates(im,coords,order=1) for im in images])


def correlation(a,b):
    a = a.reshape(a.shape[0],-1).astype(float)
    b = b.ravel().astype(float)
    a -= a.mean(axis=1,keepdims=True)
    b -= b.mean()
    den = np.linalg.norm(a,axis=1)*np.linalg.norm(b)
    return np.divide(a@b,den,out=np.zeros_like(den),where=den>0)


def aligned_correlation(pol,template):
    """Max Pearson correlation, cyclic angular shift and ±4 radial bins.
    Fixed 40 template rows, no radial wrap, translation or reflection.
    """
    b = template[4:-4].astype(float)
    b -= b.mean()
    bn = np.linalg.norm(b)
    B = np.fft.rfft(b,axis=-1)
    best = np.full(len(pol),-1.)
    for d in range(-4,5):
        a = pol[:,4+d:44+d].astype(float)
        a -= a.mean(axis=(1,2),keepdims=True)
        A = np.fft.rfft(a,axis=-1)
        products = np.fft.irfft(np.sum(A*B.conj()[None,:,:],axis=1),n=96,axis=-1)
        den = np.linalg.norm(a.reshape(len(a),-1),axis=1)*bn
        val = np.divide(products.max(axis=1),den,out=np.zeros_like(den),where=den>0)
        best = np.maximum(best,val)
    return best


def returns(trace,anchor):
    idx,_ = find_peaks(trace,height=0.85,prominence=0.05,distance=GAP)
    return [int(j) for j in idx if j>=anchor+GAP and trace[anchor:j].min()<0.70]


def phase_test(indices):
    """Exploratory max q=2..8, fixed and free phase; same-count uniform null.
    Controls scanning q, not scanning routes/resolutions; not perception.
    """
    if len(indices)<3:
        return None
    q = np.arange(2,9)
    phi = ANGLES[np.asarray(indices)][:,None]*q[None,:]
    locked = np.cos(phi).mean(axis=0)
    free = np.abs(np.exp(1j*phi).mean(axis=0))
    rng = np.random.default_rng(264)
    null = np.stack([ANGLES[rng.choice(np.arange(2,len(ANGLES)-2),len(indices),replace=False)] for _ in range(2000)])
    phase = null[:,:,None]*q[None,None,:]
    nl = np.cos(phase).mean(axis=1).max(axis=1)
    nf = np.abs(np.exp(1j*phase).mean(axis=1)).max(axis=1)
    return {'fixed_q':int(q[np.argmax(locked)]),'fixed_score':float(locked.max()),
            'fixed_null_tail':float((1+(nl>=locked.max()).sum())/2001),
            'free_q':int(q[np.argmax(free)]),'free_score':float(free.max()),
            'free_null_tail':float((1+(nf>=free.max()).sum())/2001)}


def analyze(images):
    change = np.sqrt(np.mean((images[4:]-images[:-4])**2,axis=(1,2)))
    change = np.pad(gaussian_filter1d(change,1.5),(2,2),mode='edge')
    peaks,_ = find_peaks(change,prominence=max(0.007,0.1*float(change.max())),distance=GAP)
    gaps = np.diff(ANGLES[peaks])
    pol = log_polar(images)
    raw = [returns(correlation(images,images[a]),a) for a in ANCHORS]
    aligned = [returns(aligned_correlation(pol,pol[a]),a) for a in ANCHORS]
    return {'events':peaks.tolist(),'gap_cv':float(gaps.std()/gaps.mean()) if len(gaps)>=2 else None,
            'mean_change':float(change.mean()),'phase_test':phase_test(peaks),
            'raw_returns':raw,'aligned_returns':aligned},change


def counts(p):
    return {str(int(k)):int(v) for k,v in zip(*np.unique(p,return_counts=True))}


def runs(p):
    breaks = np.r_[0,np.flatnonzero(np.diff(p))+1,len(p)]
    return [[int(p[a]),int(a),int(b-1)] for a,b in zip(breaks[:-1],breaks[1:])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('tmp/effect-rhythm'))
    parser.add_argument('--stimuli',action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    results = {'scales':SCALES,'angles':[float(ANGLES[0]),float(ANGLES[-1]),len(ANGLES)],
               'ray_scales':[float(RAY_SCALES[0]),float(RAY_SCALES[-1]),len(RAY_SCALES)],
               'ray_angles':RAY_ANGLES.tolist(),'configs':CONFIGS,'routes':[],'rays':[]}
    for t in RAY_ANGLES:
        p = attracting_period(parameter(RAY_SCALES,t))
        results['rays'].append({'angle':float(t),'counts':counts(p),'runs':runs(p)})
    traces,period_rows = [],[]
    for s in SCALES:
        cs = parameter(s,ANGLES)
        p = attracting_period(cs)
        route = {'scale':s,'period_counts':counts(p),'period_runs':runs(p),'renders':[]}
        period_rows.append(p)
        for n,cap in CONFIGS:
            ims = np.stack([render(c,n,cap) for c in cs])
            metrics,change = analyze(ims)
            route['renders'].append({'resolution':n,'cap':cap,**metrics})
            if n == CONFIGS[-1][0]:
                traces.append(change)
                if args.stimuli:
                    from PIL import Image
                    frames = [Image.fromarray(np.uint8(255*np.flipud(im))).resize((384,384),Image.Resampling.BILINEAR) for im in ims[::2]]
                    frames[0].save(args.out/f'scale_{s:+.3f}.gif',save_all=True,append_images=frames[1:],duration=80,loop=0,optimize=False)
        a,b = [r['events'] for r in route['renders']]
        route['matched_low_to_high'] = sum(any(abs(i-j)<=3 for j in b) for i in a)
        route['matched_high_to_low'] = sum(any(abs(i-j)<=3 for j in a) for i in b)
        results['routes'].append(route)
        print('Completed S =',s,flush=True)
    (args.out/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(len(SCALES),1,sharex=True,figsize=(10,8),constrained_layout=True)
    for ax,s,change,route,p in zip(axes,SCALES,traces,results['routes'],period_rows):
        ax.plot(ANGLES/np.pi,change,color='black',lw=1)
        for t in RAY_ANGLES:
            ax.axvline(t/np.pi,color='0.7',lw=0.7,ls=':')
        ev = route['renders'][-1]['events']
        ax.scatter(ANGLES[ev]/np.pi,change[ev],s=10,color='tab:red',zorder=3)
        ax.set_ylabel(f'{s:+.3f}',rotation=0,labelpad=25)
        ax2 = ax.twinx()
        ax2.scatter(ANGLES/np.pi,np.zeros_like(p),c=np.where(p>0,p,np.nan),cmap='viridis',vmin=1,vmax=12,s=8,marker='s')
        ax2.set_ylim(-0.07,1)
        ax2.set_yticks([])
    axes[-1].set_xlabel('Twist / π (one conjugacy half)')
    fig.suptitle('Constant twist at fixed S: image-change peaks and period samples\nBlack: image RMS difference; red: events; colored baseline: detected attracting periods')
    fig.savefig(args.out/'traversal.png',dpi=180)


if __name__ == '__main__':
    main()
