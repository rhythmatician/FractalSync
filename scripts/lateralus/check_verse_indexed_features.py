"""Check historically indexed Verse 2/pre-chorus feature evidence.

Usage: python check_verse_indexed_features.py SCORE BANDS5 VERSE2_COMPONENTS PRE2_COMPONENTS
The lyric-row indexing is a historical defect, not a proposed live behavior.
"""
from pathlib import Path
import bisect,hashlib,json,sys
import numpy as np
score_path,bands_path,verse_path,pre_path=map(Path,sys.argv[1:]);load=lambda p:json.loads(p.read_text(encoding='utf-8'));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
score=load(score_path);verse=load(verse_path);pre=load(pre_path);bands=np.loadtxt(bands_path)
if score['fps']!=60 or len(bands)!=len(score['frames']) or verse['reference_sha256']!=sha(score_path) or pre['reference_sha256']!=sha(score_path) or verse['source_bands_sha256']!=sha(bands_path) or pre['source_bands_sha256']!=sha(bands_path):raise ValueError('Evidence fingerprint or clock mismatch')
root=Path(__file__).resolve().parents[2]/'docs/research/lateralus/annotations';phrases=load(root/'studio-rehearsal-phrases.json');overrides=load(root/'studio-vocal-onsets.json');onsets=[]
for p in phrases:
 if p.get('track')!='studio' or p.get('syllables') not in (1,2,3,5,8,13):continue
 x=p['start_seconds']
 if p['syllables']==3 and 100.7<x<101.4:x=101.
 elif p['syllables']==3 and 180.1<x<180.7:x=180.37
 onsets.append(next((b for a,b in overrides if abs(a-x)<.001),x))
onsets.sort();body=hat=low=0.;attacks=[];lowvals=[]
for row in bands:
 body+=.09*(row[3]-body);hat=max(max(0.,min(1.,(row[3]-body-.035)/.24)),hat*.77);attacks.append(hat);low+=.09*(row[0]-low);lowvals.append(low)
signals={s['id']:np.asarray(s['values']) for s in verse['signals']};first=round(verse['start_seconds']*60);indices=np.arange(first,first+len(signals['magenta_request']));phrase_indices=np.asarray([bisect.bisect_right(onsets,i/60) for i in indices]);indexed=np.asarray(attacks)[phrase_indices];expected=np.clip(.38*bands[indices,2]+1.12*indexed,0,1);error=float(np.max(abs(expected-signals['magenta_request'])));
if error>1e-12:raise ValueError(f'Magenta scalar mismatch: {error}')
release=np.asarray([bisect.bisect_right(onsets,i/60) for i in range(217*60,int(np.ceil(231.02*60)))]);release_values=np.asarray(lowvals)[release];pre_signals={s['id']:np.asarray(s['values']) for s in pre['signals']};bass_max=max(float(np.max(abs(pre_signals['bass_re']))),float(np.max(abs(pre_signals['bass_im']))))
if np.max(np.abs(indexed))>1e-15 or np.max(np.abs(release_values))>1e-15 or bass_max>1e-15:raise ValueError('Recorded indexed studio signals unexpectedly differ from zero')
print(f'Verse 2: {len(indices)} frames, lyric indices {phrase_indices.min()}–{phrase_indices.max()}, indexed hat max {indexed.max():.9g}, scalar error {error:.3g}; pre-chorus 2 release indices {sorted(set(release.tolist()))}, indexed low max {release_values.max():.9g}, recorded bass contribution max {bass_max:.9g}')
