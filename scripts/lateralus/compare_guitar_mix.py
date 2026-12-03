"""Compare studio guitar-stem and full-mix 550–3200 Hz detector responses.

Usage: python compare_guitar_mix.py STUDIO_MP3 STEM_WAV HISTORICAL_BANDS
The stem starts at studio time 201 s. This is an offline comparison, not a
replacement for the existing rehearsal signal or a live source separator.
"""
from pathlib import Path
import sys
from math import gcd
import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt

audio_path,stem_path,bands_path=map(Path,sys.argv[1:])
stem,rate=sf.read(stem_path,dtype='float64',always_2d=True)
info=sf.info(audio_path)
start=round(201*info.samplerate)
needed=round(len(stem)*info.samplerate/rate)
mix,_=sf.read(audio_path,start=start,frames=needed,dtype='float64',always_2d=True)
if len(mix)!=needed: raise ValueError('Full mix does not cover the stem')
if info.samplerate!=rate:
    divisor=gcd(rate,info.samplerate)
    mix=resample_poly(mix,rate//divisor,info.samplerate//divisor,axis=0)[:len(stem)]
fps=60
times=np.arange(203.55,231.02,1/fps)
positions=np.round((times-201)*rate).astype(int)
window=round(.055*rate)
def detector(audio,mono=False):
    x=audio.mean(axis=1,keepdims=True) if mono else audio
    y=sosfilt(butter(3,[550,3200],fs=rate,btype='bandpass',output='sos'),x,axis=0)
    energy=np.r_[0.,np.cumsum(np.mean(y*y,axis=1))]
    end=positions.clip(0,len(audio)); begin=(positions-window).clip(0,len(audio))
    rms=np.sqrt((energy[end]-energy[begin])/window)
    # Recreate the historical 92nd-percentile calibration over the entire
    # valid stem, not just the evaluation passage.
    all_end=np.round(np.arange(0,len(audio)/rate,1/fps)*rate).astype(int)
    valid=all_end[(all_end>window)&(all_end<len(audio))]
    all_rms=np.sqrt((energy[valid]-energy[valid-window])/window)
    return np.clip(rms/max(float(np.percentile(all_rms,92)),1e-8),0,1.5)
def follow(xs):
    body=level=0.; out=[]
    for value in xs:
        body+=(value-body)*.065
        accent=np.clip((value-body)*1.8,0,1)
        target=np.clip(.62*value+.52*accent,0,1)
        level+=(target-level)*.44
        out.append(level)
    return np.asarray(out)
guitar=detector(stem); mix_stereo=detector(mix); mix_mono=detector(mix,True)
historical=np.loadtxt(bands_path); frame=np.round(times*fps).astype(int)
def report(name,reference,comparison):
    print(name,'correlation',round(float(np.corrcoef(reference,comparison)[0,1]),4),
          'mean abs difference',round(float(np.mean(abs(reference-comparison))),4),
          'max abs difference',round(float(np.max(abs(reference-comparison))),4))
report('recovered stem vs historical column',guitar,historical[frame,4])
report('stem vs mix stereo energy',guitar,mix_stereo)
report('stem vs mix mono',guitar,mix_mono)
# Both followers start at the same point; ignore first second of warm-up.
report('zoom multiplier (after warm-up)',1+.21*follow(guitar)[fps:],1+.21*follow(mix_mono)[fps:])
