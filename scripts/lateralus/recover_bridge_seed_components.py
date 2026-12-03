"""Recover bridge seed with original holds and Swing entrance.

Usage: python recover_bridge_seed_components.py SCORE BANDS3 BANDS5 REPLAY_DIR OUTPUT
REPLAY_DIR holds bridge-recovery modes and the original before-cardioid-run,
before-spiral-transition-stretch and spiral-seed-journey snapshots.
"""
from pathlib import Path
import hashlib,json,sys
import numpy as np
score_path,bands_path,bands5_path,root,out=map(Path,sys.argv[1:])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8'))
score=load(score_path);frames=np.asarray(score['frames'],dtype=float);bands=np.loadtxt(bands_path);bands5=np.loadtxt(bands5_path)
if score['fps']!=60 or len(bands)!=len(frames) or len(bands5)!=len(frames) or np.max(abs(bands[:,:3]-bands5[:,:3]))>1e-12:raise ValueError('Clock or bands mismatch')
names=['default','anchor','pulse','low','thump'];paths={n:root/f'bridge-recovery-{n}.json' for n in names};replays={n:np.asarray(load(paths[n])['frames'],dtype=float) for n in names};snapshots={n:root/n for n in ['lateralus-before-cardioid-run-20261130.json','lateralus-before-spiral-transition-stretch.json','lateralus-spiral-seed-journey.json']};saved={n:np.asarray(load(path)['frames'],dtype=float) for n,path in snapshots.items()}
if any(len(a)!=len(frames) for a in list(replays.values())+list(saved.values())):raise ValueError('Replay clock mismatch')
first,last=round(289*60),round(377*60);times=np.arange(first,last)/60;n=last-first; smooth=lambda x:(u:=np.clip(x,0,1))**3*(10-15*u+6*u*u)
gen=replays['default'][first:last,0]+1j*replays['default'][first:last,1];terms={name:(replays[name][first:last,0]+1j*replays[name][first:last,1]) for name in ['anchor','pulse','low','thump']};check=(times>=290)&(times<371);error1=float(np.max(abs((sum(terms.values())-gen)[check])))
if error1>2e-12:raise ValueError(f'Bridge inspection mismatch {error1}')
# The previous edit overwrote the first second with one sampled input seed.
entry=saved['lateralus-before-cardioid-run-20261130.json'][round(290*60),:2];entry=complex(*entry)
# 370.5–371 fades the existing seed toward its 371 s value, then 371–377
# is an independently authored smooth journey between saved endpoints.
start=complex(*saved['lateralus-before-spiral-transition-stretch.json'][round(371*60),:2]);end=complex(*saved['lateralus-spiral-seed-journey.json'][round(377*60),:2]);fade=smooth((times-370.5)/.5)
for value in terms.values():
 value[times<290]=0;mask=(times>=370.5)&(times<371);value[mask]*=(1-fade[mask]);value[times>=371]=0
# Recover the frozen endpoints from independently replayed original sources.
swing_names=['anchor','cyan','cartesian'];swing_paths={name:root/f'swing-recovery-{name}.json' for name in swing_names};swing={name:np.asarray(load(path)['frames'],dtype=float) for name,path in swing_paths.items()}
def point(a,index):return complex(*a[index,:2])
entry_parts={name:point(replays[name],290*60) for name in ['anchor','pulse','low','thump']};start_parts={name:point(replays[name],371*60) for name in ['anchor','pulse','low','thump']};end_parts={name:point(swing[name],377*60) for name in swing_names}
held_error=max(abs(sum(entry_parts.values())-entry),abs(sum(start_parts.values())-start),abs(sum(end_parts.values())-end))
if held_error>2e-12:raise ValueError(f'Held source mismatch {held_error}')
for name in ['anchor','pulse','low','thump']:
 value=np.zeros(n,dtype=complex);value[times<290]=entry_parts[name];mask=(times>=370.5)&(times<371);value[mask]=start_parts[name]*fade[mask];mask=times>=371;value[mask]=start_parts[name]*(1-smooth((times[mask]-371)/6));terms['held_'+name]=value
for name in swing_names:
 value=np.zeros(n,dtype=complex);mask=times>=371;value[mask]=end_parts[name]*smooth((times[mask]-371)/6);terms['swing_'+name]=value
actual=frames[first:last,0]+1j*frames[first:last,1];error=float(np.max(abs(sum(terms.values())-actual)))
if error>2e-12:raise ValueError(f'Approved seed mismatch {error}')
labels={'anchor':('Bridge real-axis anchor','Timed real-axis navigation and kick-target alignment with true section blends.'),'pulse':('Six-eighth timed pulse','Timed 6-eighth pulse with original alignment and section blends; not CycleBank.'),'low':('Low RMS response','Original low-band signal with true alignment and section blends.'),'thump':('Kick thump','Smoothed low-band transient and arm/alignment weights.'),'hold_and_swing':('Held seed and Swing journey','Opening hold captures prior input value, then 370.5 s hold and the authored 371–377 s Swing route. Held values can contain audio history.')}
for name in ['anchor','pulse','low','thump']:
 labels['held_'+name]=('Held bridge '+name, 'Original bridge component captured at the 290s or 371s boundary and held/interpolated.')
for name in swing_names:
 labels['swing_'+name]=('Swing endpoint '+name, 'Original Swing component captured at 377s and interpolated; captured audio is not live.')
signals=[]
for name,value in terms.items():
 for axis,part in [('re',value.real),('im',value.imag)]:signals.append({'id':f'{name}_{axis}','label':labels[name][0],'source':labels[name][1],'units':'complex c','values':part.tolist()})
result={'reference_sha256':sha(score_path),'bands_sha256':sha(bands_path),'source_bands_sha256':sha(bands5_path),'historical_replay_sha256':{name:sha(p) for name,p in paths.items()},'historical_snapshot_sha256':{name:sha(p) for name,p in snapshots.items()},'swing_replay_sha256':{name:sha(p) for name,p in swing_paths.items()},'max_held_source_error':held_error,'sample_rate_hz':60,'start_seconds':first/60,'end_seconds':last/60,'max_reference_error':error,'max_generator_term_error':error1,'signals':signals}
out.write_text(json.dumps(result,separators=(',',':'))+'\n',encoding='utf-8');print(f'{n} frames; generator term error {error1:.3g}; approved score error {error:.3g}')
