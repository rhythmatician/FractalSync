"""Check verified historical Verse 2 generator replays through the Rust preview.

Arguments: BASELINE_REPLAY EDITED_REPLAY PREVIEW_BINARY. Both replays must
come from the same historical source inputs and differ only in routing.
"""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

root=Path(__file__).resolve().parents[2]
score=json.loads((root/'docs/research/lateralus/choreography-snapshot.json').read_text())
baseline=json.loads(Path(sys.argv[1]).read_text())['frames']
edited=json.loads(Path(sys.argv[2]).read_text())['frames']
original=np.asarray(score['frames']); base=np.asarray(baseline); change=np.asarray(edited)
def run(replay):
    p=subprocess.run([sys.argv[3]],input=json.dumps({'automation':{'version':1,'scenes':[]},'score':score,
        'verse2_replays':{'baseline':baseline,'edited':replay}}),text=True,capture_output=True,check=True)
    return np.asarray(json.loads(p.stdout)['frames'])
if not np.array_equal(run(baseline),original): raise AssertionError('Default replay changed the approved score')
actual=run(edited); expected=original.copy(); mask=(np.arange(len(original))/60>=178.68)&(np.arange(len(original))/60<203.55)
expected[mask,:2]+=change[mask,:2]-base[mask,:2]
error=np.max(np.abs(actual-expected)); changed=np.count_nonzero(np.any(actual!=original,axis=1))
print(f'{changed} changed frames; maximum full-score error {error:.3g}')
if error>1e-15 or changed==0: raise AssertionError('Edited replay differs from expected isolated Verse 2 delta')
