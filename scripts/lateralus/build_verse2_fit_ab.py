"""Build a studio-clock A/B of the approved Verse 2 and metric-grid fit.

Usage: python scripts/lateralus/build_verse2_fit_ab.py OUTPUT
The candidate replaces the recovered baseline with the fitted path while
retaining the exact recorded Drive and all other score fields. No source or
approved score is modified. The two path-only arrays remove recorded Drive.
"""
from pathlib import Path
import hashlib,json,subprocess,sys,tempfile
import numpy as np

root=Path(__file__).resolve().parents[2]
score_path=root/'docs/research/lateralus/choreography-snapshot.json'
trace_path=root/'docs/research/lateralus/choreography-verse2-c-components.json'
plan_path=root/'docs/research/lateralus/choreography-verse2-path.json'
out=Path(sys.argv[1]).resolve()
def sha(p:Path)->str:return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p:Path):return json.loads(p.read_text(encoding='utf-8'))
score=read(score_path);trace=read(trace_path);plan=read(plan_path);reference_hash=sha(score_path)
if trace['reference_sha256']!=reference_hash or plan['reference_sha256']!=reference_hash or trace['bands_sha256']!=plan['bands_sha256'] or trace['source_bands_sha256']!=plan['source_bands_sha256']:
 raise SystemExit('Score, recovered component trace and path fit fingerprints differ')
with tempfile.TemporaryDirectory(prefix='fractal-verse2-ab-') as temp:
 temp=Path(temp);full_path=temp/'full.json';original_path=temp/'original.json';fit_path=temp/'fit.json'
 subprocess.run(['cargo','run','--release','-p','runtime_core','--example','compare_verse2_fit','--',str(score_path),str(trace_path),str(plan_path),str(full_path),str(original_path),str(fit_path)],cwd=root,check=True)
 ref=np.asarray(score['frames'],float);full=np.asarray(read(full_path)['frames'],float);old=np.asarray(read(original_path)['frames'],float);fit=np.asarray(read(fit_path)['frames'],float)
 first=round(trace['start_seconds']*60);count=len(trace['signals'][0]['values']);end=first+count
 if not (np.array_equal(ref[:first],full[:first]) and np.array_equal(ref[end:],full[end:]) and np.array_equal(ref[:,2:],full[:,2:])):
  raise SystemExit('Candidate unexpectedly changed other frames or channels')
 error=np.linalg.norm(fit[first:end,:2]-old[first:end,:2],axis=1)
 artifact={'reference_sha256':reference_hash,'trace_sha256':sha(trace_path),'fit_sha256':sha(plan_path),'first_frame':first,'sample_rate_hz':60,'frames':count,'max_complex_error':float(error.max()),'rms_complex_error':float(np.sqrt(np.mean(error**2))),'max_error_time':float((first+np.argmax(error))/60),'fit_metadata':plan['fit'],'source_note':'Approximate bounded metric-grid piecewise route. Full candidate swaps only the historical baseline; recorded Drive and all presentation parameters are unchanged. Path-only scores suppress recorded Drive within Verse 2.','full_candidate':full[first:end,:2].tolist(),'original_path_only':old[first:end,:2].tolist(),'candidate_path_only':fit[first:end,:2].tolist()}
 out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(artifact,separators=(',',':'))+'\n',encoding='utf-8');print(f'{count} frames; max complex error {error.max():.9g}; RMS {np.sqrt(np.mean(error**2)):.9g}; output {out}')
