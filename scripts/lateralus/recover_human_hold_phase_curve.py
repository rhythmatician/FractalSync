"""Verify Human held stored phase and export C2 probe."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.interpolate import BPoly
D=Path(__file__).resolve().parents[2]/'docs/research/lateralus';raw=(D/'constant-palette-phase.json').read_bytes();src=json.loads(raw);sraw=(D/'choreography-snapshot.json').read_bytes();score=np.asarray(json.loads(sraw)['frames']);sha=lambda x:hashlib.sha256(x).hexdigest()
if sha(sraw)!=src['reference_sha256']:raise ValueError('score mismatch')
first,last=23940,24056;start,end=first/60,last/60;t=np.arange(first,last+1)/60;phase=src['spans'][1]['value'];err=float(np.max(abs(score[first:last+1,5]-phase)))
if err>1e-12 or src['spans'][1]['first_frame']!=first or src['spans'][1]['end_frame_exclusive']!=last+1:raise ValueError('phase hold mismatch')
mid=(start+end)/2;target=phase+.15;w=BPoly.from_derivatives([start,mid,end],[[0.,0.,0.],[.15,0.,0.],[0.,0.,0.]])(t)
out={'version':1,'reference_sha256':src['reference_sha256'],'source_sha256':sha(raw),'fps':60,'first_frame':first,'end_frame_inclusive':last,'start_seconds':start,'end_seconds':end,'reference_phase':phase,'probe_time':mid,'probe_value':target,'probe_phase':(phase+w).tolist(),'validation':{'phase_max_error':err},'limitations':'Studio phase inherited from the slowdown; source-bound inherited phase conflicts with other changed phase operations. Visible overlays and offline insert are separate.'}
(D/'human-hold-phase-curve.json').write_text(json.dumps(out,separators=(',',':'))+'\n');print(len(t),err)
