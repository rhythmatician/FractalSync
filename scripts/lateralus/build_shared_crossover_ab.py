"""Append a shared crossover variant to the studio guitar A/B artifact.

Arguments: A_B_JSON RETUNED_JSON FIVE_BAND_TEXT FINALE_JSON GEODESICS_JSON.
The retuned signal comes from extract_crossover_ab.mjs. Generator differences
are applied only over pre-chorus 2; the approved score is never modified.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

root=Path(__file__).resolve().parents[2]
artifact_path,retuned_path,bands_path,finale_path,routes_path=map(Path,sys.argv[1:])
artifact=json.loads(artifact_path.read_text()); retuned=json.loads(retuned_path.read_text())
score_path=root/'docs/research/lateralus/choreography-snapshot.json';score=json.loads(score_path.read_text())
if hashlib.sha256(score_path.read_bytes()).hexdigest()!=artifact['reference_sha256'] or any(artifact[k]!=retuned[k] for k in ('reference_sha256','audio_sha256','fps')): raise ValueError('A/B sources do not match')
for path,expected in [(bands_path,'7a5b3a9c8fd6bbb297d824ef3782f237aa195b028fbd15c02b6f4da80e204884'),
                      (finale_path,'7420389af27402db53fc9bed1bbf0b5a6f09bb17e0fbdb413ec2187fadcfc6c3'),
                      (routes_path,'22644906fbdf88bf8cc3f6a9f5a6f7b735bee200cbd45e4b1c170d1063277c6a')]:
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected: raise ValueError(f'Source mismatch: {path}')
original=np.loadtxt(bands_path); modified=original.copy(); values=np.asarray(retuned['values']); fps=score['fps']
if original.shape!=(len(score['frames']),5) or values.shape!=(len(original),3): raise ValueError('Mismatched feature clock')
i=np.arange(len(original)); t=i/fps; inside=(t>=203.55)&(t<231.02)
modified[inside,:3]=values[inside]
def ease(x):
    u=np.clip(x,0,1);return u**3*(10+u*(-15+6*u))
# The fifth input is the guitar zoom's source. Bring in the shared mix mid band
# with the same edge windows as the cutoff transition; restore the stem after.
w=ease((t-203.55)/.65)*(1-ease((t-230.37)/.65))
modified[inside,4]=(1-w[inside])*original[inside,4]+w[inside]*values[inside,1]
with tempfile.TemporaryDirectory(prefix='fractalsync-guitar-ab-') as temp:
    temp=Path(temp); new_bands=temp/'bands.txt';np.savetxt(new_bands,modified,fmt='%.10f')
    executable=root/'target/release/examples'/('rehearse_lateralus_full.exe' if sys.platform=='win32' else 'rehearse_lateralus_full')
    if not executable.exists(): raise FileNotFoundError('Build the release rehearse_lateralus_full example first')
    phrases=root/'docs/research/lateralus/annotations/studio-rehearsal-phrases.json'
    def replay(bands,name):
        path=temp/name
        subprocess.run([str(executable),str(bands),str(finale_path),str(phrases),str(routes_path),str(path)],cwd=root,check=True,capture_output=True)
        return np.asarray(json.loads(path.read_text())['frames'])
    baseline=replay(bands_path,'baseline.json'); edited=replay(new_bands,'edited.json')
reference=np.asarray(score['frames']); first=artifact['first_frame'];last=first+len(artifact['variants'][0]['frames'])
end_weight=ease((231.02-t[first:last])/.8)
variant=reference[first:last].copy()+(edited[first:last]-baseline[first:last])*end_weight[:,None]
delta=variant-reference[first:last]
print('shared crossover max deltas by score column:',np.max(abs(delta),axis=0).tolist())
artifact['variants']=[x for x in artifact['variants'] if x['id']!='shared_crossover']
artifact['variants'].append({'id':'shared_crossover','label':'Shared 550/3200 Hz crossover + mid-driven guitar zoom',
    'description':'Cutoffs ease from 180/1600 to 550/3200 and back inside this passage; the shared mid band replaces the guitar input. Low, mid and high also drive their existing generator mappings. The comparison eases its residual back to the approved score over the final 0.8 seconds.',
    'frames':variant.tolist()})
artifact_path.write_text(json.dumps(artifact,separators=(',',':'))+'\n')
