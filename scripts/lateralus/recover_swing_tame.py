"""Recover original 6:21 seed-taming time curve and timing probes."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];source=Path(sys.argv[1]);out=Path(sys.argv[2]);raw=source.read_bytes();reference=(ROOT/'docs/research/lateralus/choreography-snapshot.json').read_bytes();a=np.asarray(json.loads(raw)['frames']);b=np.asarray(json.loads(reference)['frames']);fps=60;first=381*fps;end=399*fps;i=np.arange(first,end);t=i/fps
if hashlib.sha256(raw).hexdigest()!='6c594abed07310e734e562bcb58c0e99aa9e4c942fed092d4910314d2aba7874':raise ValueError('wrong pre-tame source')
def ease(x):
 u=np.clip(x,0,1);return u**4*(35+u*(-84+u*(70-20*u)))
fixed=np.array([-.745,-.113]);old=a[i,:2]
def evaluate(duration):return old+(fixed-old)*ease((t-381.)/duration)[:,None]
ref=evaluate(14);error=float(np.max(abs(ref-b[i,:2])))
if error>1e-12:raise ValueError(f'approved seed mismatch {error}')
result={'version':1,'reference_sha256':hashlib.sha256(reference).hexdigest(),'pre_tame_sha256':hashlib.sha256(raw).hexdigest(),'fps':60,'first_frame':first,'end_frame_exclusive':end,'fixed_seed':fixed.tolist(),'reference_start_seconds':381.,'reference_duration_seconds':14.,'pre_tame_seed':old.tolist(),'probe_durations':[10.,18.],'probe_seed':[evaluate(10).tolist(),evaluate(18).tolist()],'validation':{'approved_seed_max_error':error},'limitations':'Recorded studio pre-tame seed; editing timing does not regenerate audio analysis. Fixed timed camera stays unchanged; Human tracking and frozen offline footage remain separate.'}
out.write_text(json.dumps(result,separators=(',',':'))+'\n');print('source frames',len(i),'max error',error)
