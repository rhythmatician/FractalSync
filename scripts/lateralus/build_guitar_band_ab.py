"""Build a studio-only A/B of stem vs full-mix pre-chorus guitar zoom.

Arguments: STUDIO_MP3 STEM_WAV OUTPUT_JSON. The variant swaps only the
recovered guitar multiplier; all other approved frame values remain intact.
"""
import hashlib
import json
from math import gcd
from pathlib import Path
import sys

import numpy as np
import soundfile as sf
from scipy.signal import butter,resample_poly,sosfilt

root=Path(__file__).resolve().parents[2]
score_path=root/'docs/research/lateralus/choreography-snapshot.json'
camera_path=root/'docs/research/lateralus/pre2-post2-camera.json'
audio_path,stem_path,output=map(Path,sys.argv[1:])
digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
score=json.loads(score_path.read_text()); camera=json.loads(camera_path.read_text())
if digest(score_path)!=camera['reference_sha256']: raise ValueError('Camera evidence does not match score')
if digest(audio_path)!='c94dfa6f30e65fbd84080721fca8602c9e9685fffb6ed0c8809bd7eb5da11525': raise ValueError('Studio audio mismatch')
if digest(stem_path)!='34843aa2b98435110bd960a9ccc51370c5764cfeff9a840ee2b0c34c163b12c7': raise ValueError('Guitar stem mismatch')
stem,rate=sf.read(stem_path,dtype='float64',always_2d=True); info=sf.info(audio_path)
needed=round(len(stem)*info.samplerate/rate)
mix,_=sf.read(audio_path,start=round(201*info.samplerate),frames=needed,dtype='float64',always_2d=True)
if len(mix)!=needed: raise ValueError('Studio excerpt too short')
if info.samplerate!=rate:
    d=gcd(rate,info.samplerate); mix=resample_poly(mix,rate//d,info.samplerate//d,axis=0)[:len(stem)]
# Match the historical guitar detector, but use the mono full mix. This is an
# independent band, not a change to the song-wide crossover.
samples=mix.mean(axis=1); filtered=sosfilt(butter(3,[550,3200],fs=rate,btype='bandpass',output='sos'),samples)
energy=np.r_[0.,np.cumsum(filtered*filtered)]; window=round(.055*rate)
frames=np.round(np.arange(0,len(samples)/rate,1/60)*rate).astype(int); valid=frames[(frames>window)&(frames<len(samples))]
scale=max(float(np.percentile(np.sqrt((energy[valid]-energy[valid-window])/window),92)),1e-8)
end=frames.clip(0,len(samples)); begin=(frames-window).clip(0,len(samples)); rms=np.clip(np.sqrt((energy[end]-energy[begin])/window)/scale,0,1.5)
body=follow=0.; values=[]
for x in rms:
    body+=(x-body)*.065; accent=np.clip((x-body)*1.8,0,1); target=np.clip(.62*x+.52*accent,0,1)
    follow+=(target-follow)*.44; values.append(follow)
segment=camera['prechorus2']; first=segment['first_frame']; last=segment['end_frame_exclusive']; source=np.asarray(score['frames'],float)
frames=source[first:last].copy(); idx=np.arange(first,last)-201*60
if min(idx)<0 or max(idx)>=len(values): raise ValueError('Mix detector does not cover passage')
new_multiplier=1+np.asarray(segment['guitar_gain'])*np.asarray(values)[idx]
old_multiplier=np.asarray(segment['guitar_multiplier'])
if np.max(abs(frames[:,4]-1.35*old_multiplier*np.asarray(segment['kick_multiplier'])))>1e-12: raise ValueError('Original camera components no longer match')
frames[:,4]*=new_multiplier/old_multiplier
artifact={'reference_sha256':digest(score_path),'audio_sha256':digest(audio_path),'fps':score['fps'],'first_frame':first,
          'detector_first_frame':201*60,'full_mix_detector':rms.tolist(),
          'variants':[{'id':'full_mix_independent','label':'Full mix 550–3200 Hz, independent guitar-zoom band',
                       'description':'Mono full mix, 55 ms RMS, 92nd-percentile calibration over the stem excerpt, historical follower; no crossover or other parameter changes.',
                       'frames':frames.tolist()}]}
output.write_text(json.dumps(artifact,separators=(',',':'))+'\n')
print(f'{len(frames)} frames; maximum zoom change {np.max(abs(frames[:,4]-source[first:last,4])):.6g}')
