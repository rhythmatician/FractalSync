"""Offline diagnostic of two-stage spectra, not a canonical extractor or full JTFS.
Requires NumPy and Matplotlib. Run: python check_two_stage_spectra.py --out DIR
"""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
from pathlib import Path
import numpy as np


def relative_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a-b)/max(float(np.linalg.norm(a)), 1e-15))


def am_fixture(rate: float) -> tuple[dict, np.ndarray, dict[str, np.ndarray]]:
    # Independent reference of the inspected features/2 formulas. No call to Rust.
    fs, nfft, hop, n = 48000, 4096, 1024, 375
    t = np.arange(n*hop+nfft)/fs
    pcm = ((.2+.1*np.cos(2*np.pi*rate*t))*np.cos(2*np.pi*1500*t)).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(pcm, nfft)[::hop].astype(float)
    w = .5-.5*np.cos(2*np.pi*np.arange(nfft)/nfft)
    w /= np.sqrt(np.mean(w*w))
    mags = np.abs(np.fft.rfft(frames*w, axis=1))
    raw_flux = np.mean(np.diff(mags, axis=0)**2, axis=1)
    compress = lambda x: np.log1p(100*x)/np.log(101)
    flux = compress(raw_flux)
    onset = compress(raw_flux.copy())
    rms = compress(np.sqrt(np.mean(frames[1:]**2, axis=1)))
    tick = (np.arange(1,n+1)*hop+nfft)/fs
    signed_bin = np.diff(mags[:,128])
    traces = {'RMS':rms, 'flux':flux, 'signed bin difference':signed_bin}
    stats = {}
    for name,x in traces.items():
        spec = np.abs(np.fft.rfft(x-x.mean()))*2/n
        freq = np.fft.rfftfreq(n,hop/fs)
        amp = lambda f: float(spec[np.argmin(np.abs(freq-f))])
        stats[name] = {'peak_hz':float(freq[1+np.argmax(spec[1:])]), 'amplitude_f':amp(rate), 'amplitude_2f':amp(2*rate)}
    return {'modulation_hz':rate, 'onset_flux_identical':bool(np.array_equal(onset,flux)), 'observations':n, 'features':stats},tick,traces


def phase_scramble(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    X = np.fft.fftn(x)
    R = np.fft.fftn(rng.normal(size=x.shape))
    unit = R/np.maximum(np.abs(R),1e-300)
    Y = np.abs(X)*unit
    Y.flat[0] = X.flat[0]
    return np.fft.ifftn(Y).real


def two_stage(x: np.ndarray, banks: list[np.ndarray], modulation: list[np.ndarray]) -> tuple[np.ndarray,np.ndarray]:
    # Complex band-pass -> envelope -> another band-pass -> mean square.
    # Circular FFT convolution, no causal claim, no tight-frame or full JTFS claim.
    X = np.fft.fftn(x-x.mean())
    scale = max(float(np.var(x)), 1e-30)
    p1, p2 = [], []
    for bank in banks:
        z = np.fft.ifftn(X*bank)
        envelope = np.abs(z)
        p1.append(np.mean(envelope**2)/scale)
        E = np.fft.fftn(envelope-envelope.mean())
        p2.extend(np.mean(np.abs(np.fft.ifftn(E*m))**2)/scale for m in modulation)
    return np.asarray(p1),np.asarray(p2)


def gaussian_band(r: np.ndarray, f: float, sigma: float) -> np.ndarray:
    b = np.exp(-.5*((r-f)/sigma)**2)
    b.flat[0] = 0
    return b


def compare(x: np.ndarray, banks: list[np.ndarray], modulation: list[np.ndarray], rng: np.random.Generator, shift: tuple[int,...]) -> tuple[dict,np.ndarray]:
    a,b=two_stage(x,banks,modulation)
    # Predeclare controls. All shifts are circular, no interpolation.
    controls = {'circular_shift':np.roll(x,shift,axis=tuple(range(x.ndim))), 'gain_and_offset':2*x+.7}
    for i in range(8):
        controls[f'phase_scramble_{i}']=phase_scramble(x,rng)
    rows={}
    for name,y in controls.items():
        u,v=two_stage(y,banks,modulation)
        rows[name]={ 'stage1_relative_l2':relative_distance(a,u), 'stage2_relative_l2':relative_distance(b,v), 'normalized_power_relative_l2':relative_distance(np.abs(np.fft.fftn(x-x.mean()))**2/np.var(x), np.abs(np.fft.fftn(y-y.mean()))**2/np.var(y)) }
    return {'stage1_coefficients':len(a),'stage2_coefficients':len(b),'comparisons':rows},controls['phase_scramble_0']


def julia(c: complex, n: int = 192) -> np.ndarray:
    # Fixed camera and pre-palette monotone escape field, NOT canonical renderer.
    x = (np.arange(n)+.5)*3.2/n-1.6
    z=x[None,:]+1j*x[::-1,None]
    live=np.ones(z.shape,bool)
    image=np.ones(z.shape)
    for k in range(240):
        z[live]=z[live]**2+c
        gone=live & (np.abs(z)>4)
        nu=k+2-np.log2(np.log(np.abs(z[gone])))
        image[gone]=1-np.exp(-np.maximum(nu,0)/12)
        live[gone]=False
        if not live.any(): break
    return image


def chirps() -> tuple[dict, np.ndarray, np.ndarray]:
    # Fixed Gaussian analytic filter bank on a finite synthetic up-chirp.
    # Mirror the observed field in time for exact reversal control.
    fs,n=4096,4096
    t=np.arange(n)/fs
    f0, octaves=180.,2.
    phase=2*np.pi*f0*np.expm1(np.log(2)*octaves*t)/(np.log(2)*octaves)
    pcm=np.cos(phase)*np.sin(np.pi*t)**2
    freq=np.fft.fftfreq(n,1/fs)
    X=np.fft.fft(pcm)
    bands=180*2**np.linspace(-.6,2.6,65)
    up=np.stack([np.abs(np.fft.ifft(X*gaussian_band(freq,f,.075*f))) for f in bands])[:,::16]
    down=up[:,::-1].copy()
    # Temporal-only power versus joint directional power of the same scalogram.
    def measure(a: np.ndarray) -> tuple[np.ndarray,float]:
        a=a-a.mean(axis=1,keepdims=True)
        T=np.abs(np.fft.fft(a,axis=1))**2
        p=np.abs(np.fft.fft2(a))**2
        k=np.fft.fftfreq(a.shape[0])[:,None]
        w=np.fft.fftfreq(a.shape[1])[None,:]
        mask=(k!=0)&(w!=0)&(np.abs(w)<.5)&(np.abs(k)<.5)
        opp=p[mask & (k*w<0)].sum(); same=p[mask & (k*w>0)].sum()
        return T, float((opp-same)/(opp+same))
    U,u=measure(up);D,d=measure(down)
    return {'time_only_power_relative_l2':relative_distance(U,D), 'joint_direction_index_up':u,'joint_direction_index_down':d, 'scope':'time reversal of same scalogram; no causality or actual bend classifier'},up,down


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(343140)
    am,t,traces=am_fixture(2.0)
    am5,_,_=am_fixture(5.0)
    # Synthetic equal-power acoustic comb; identical frequencies and strengths,
    # different phase organization. Full record length is two seconds.
    fs,n=8192,16384;t_audio=np.arange(n)/fs
    audio=sum(np.cos(2*np.pi*f*t_audio) for center in (440,840) for f in range(center-40,center+41,8))/22
    f=np.fft.fftfreq(n,1/fs)
    ab=[gaussian_band(f,center,50) for center in (440,840)]
    amods=[gaussian_band(np.abs(f),center,max(2,center*.3)) for center in (4,8,16,32,64,128)]
    audio_result,audio_scramble=compare(audio,ab,amods,rng,(179,))
    image=julia(-.745+.113j)
    q=np.fft.fftfreq(image.shape[0])*image.shape[0]
    kx,ky=np.meshgrid(q,q);r=np.hypot(kx,ky)
    ib=[]
    for center in (4,8,16,32,64):
        for angle in np.arange(6)*np.pi/6:
            b=np.exp(-.5*((kx-center*np.cos(angle))**2+(ky-center*np.sin(angle))**2)/(.35*center)**2);b[0,0]=0;ib.append(b)
    imods=[gaussian_band(r,center,.4*center) for center in (2,4,8,16,32)]
    image_result,image_scramble=compare(image,ib,imods,rng,(17,29))
    chirp_result,up,down=chirps()
    data={'scope':'offline exploratory independent formulas, no Rust execution or perceptual tests', 'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'python':platform.python_version(), 'numpy':np.__version__,'am_fixtures':[am,am5],'audio':audio_result,'julia':image_result,'joint_direction':chirp_result}
    (args.out/'two-stage-results.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,3,figsize=(12.6,7.6),layout='constrained')
    ax=axs[0,0];nobs=len(t);fobs=np.fft.rfftfreq(nobs,1024/48000)
    for name in ('RMS','flux'):
        x=traces[name];s=np.abs(np.fft.rfft(x-x.mean()));s/=s.max();ax.plot(fobs,s,label=name)
    ax.set(xlim=(0,12),xlabel='Modulation (Hz)',ylabel='Relative peak amplitude',title='2 Hz AM: extractor diagnostic');ax.legend()
    for ax,x,title in [(axs[0,1],audio,'Aligned partial phases'),(axs[0,2],audio_scramble,'Same spectrum, randomized phase')]:
        ax.plot(t_audio[:int(.25*fs)],x[:int(.25*fs)],lw=.6);ax.set(xlabel='Time (s)',ylabel='PCM amplitude',ylim=(-1.05,1.05),title=title)
    for ax,x,title in [(axs[1,0],image,'Julia escape field'),(axs[1,1],image_scramble,'Same 2D power spectrum')]:
        ax.imshow(x,cmap='gray',vmin=image.mean()-2.5*image.std(),vmax=image.mean()+2.5*image.std());ax.set_title(title);ax.axis('off')
    ax=axs[1,2]
    labels=['Audio','Julia'];results=[audio_result,image_result]
    a=[max(v['stage1_relative_l2'] for k,v in d['comparisons'].items() if k.startswith('phase')) for d in results]
    b=[np.median([v['stage2_relative_l2'] for k,v in d['comparisons'].items() if k.startswith('phase')]) for d in results]
    x=np.arange(2);ax.bar(x-.16,a,.32,label='Stage 1 (max)');ax.bar(x+.16,b,.32,label='Stage 2 (median)');ax.set_xticks(x,labels);ax.set(ylabel='Relative L2 descriptor difference',title='8 phase-scrambled controls per input');ax.legend(fontsize=8)
    fig.suptitle('Second-order structure can distinguish signals with identical power spectra')
    fig.savefig(args.out/'two-stage-comparison.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(8,3.8),layout='constrained')
    for ax,x,title in [(axs[0],up,'Rising chirp'),(axs[1],down,'Time-reversed field')]:
        ax.imshow(x,aspect='auto',origin='lower',extent=[0,1,-.6,2.6],cmap='magma');ax.set(xlabel='Time (s)',ylabel='Octaves from 180 Hz',title=title)
    fig.suptitle(f'Joint direction index: {chirp_result["joint_direction_index_up"]:+.3f} vs {chirp_result["joint_direction_index_down"]:+.3f}');fig.savefig(args.out/'joint-direction.png',dpi=160)

if __name__=='__main__': main()
