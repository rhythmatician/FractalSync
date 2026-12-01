"""Recover Swing's absolute phase from its original timed/audio anchor."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def main():
    bands_path,score_path,output_path=map(Path,sys.argv[1:4])
    band_bytes,score_bytes=bands_path.read_bytes(),score_path.read_bytes()
    bands=np.loadtxt(bands_path)
    score=json.loads(score_bytes)
    fps=score["fps"]
    frames=np.asarray(score["frames"],dtype=float)
    if fps!=60 or len(bands)!=len(frames) or bands.shape[1]<3:
        raise ValueError("wrong studio clock or feature length")
    mid=0.
    for x in bands[:300*fps+1,1]:
        mid+=(x-mid)*.018
    anchor=7.5+.09+.05*mid
    indices=np.arange(372*fps,396*fps)
    t=indices/fps
    u=np.clip((t-372.)/1.5,0,1)
    entry=u**4*(35+u*(-84+u*(70-20*u)))
    phase=anchor+(t-372.)/5.*entry
    error=float(np.max(abs(phase-frames[indices,5])))
    if error>1e-12:
        raise ValueError(f"Swing phase differs from approved: {error}")
    out={"version":1,"fps":fps,"reference_sha256":hashlib.sha256(score_bytes).hexdigest(),
         "bands_sha256":hashlib.sha256(band_bytes).hexdigest(),"first_frame":int(indices[0]),
         "end_frame_exclusive":int(indices[-1]+1),"anchor_phase":anchor,
         "anchor_components":{"prior_chorus_cycles":7.5,"bridge_base":.09,
                              "mid_gain":.05,"mid_smoothing":.018,"sample_seconds":300.,
                              "smoothed_mid":float(mid)},
         "automation":{"start_seconds":372.,"period_seconds":5.,"entry_seconds":1.5,"entry_shape":"septic_smoothstep"},
         "phase":phase.tolist(),"max_phase_error":error,
         "limitations":"Pinned studio features; phase freezes a prior t=300 anchor. The t=372–396 interval is after that anchor. Earlier bridge frames use the same future anchor and need separate causal treatment. Shader/page overlays and color perception are separate."}
    output_path.write_text(json.dumps(out,separators=(",", ":"))+"\n",encoding="utf-8")
    print(json.dumps({"frames":len(indices),"anchor":anchor,"max_phase_error":error}))


if __name__=="__main__":main()
