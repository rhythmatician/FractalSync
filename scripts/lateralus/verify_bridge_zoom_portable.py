"""Replay bridge zoom from original controls and captured CycleBank phases."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def main():
    artifact_path,score_path=map(Path,sys.argv[1:3])
    d=json.loads(artifact_path.read_bytes())
    score_bytes=score_path.read_bytes()
    if hashlib.sha256(score_bytes).hexdigest()!=d["reference_sha256"]:
        raise ValueError("wrong reference")
    score=json.loads(score_bytes)
    fps=score["fps"]
    if fps!=d["fps"]:
        raise ValueError("frame clock differs")
    frames=np.arange(d["first_frame"],d["end_frame_exclusive"])
    t=frames/fps
    beats=(t-289)/(.705881*.5)
    five=.5+.5*np.cos(2*np.pi*beats/5.)
    six=.5+.5*np.cos(2*np.pi*beats/6.)
    narrow=five**6
    cues=np.array([289.,297.,305.,322.,20327/60.,372.])
    section=np.searchsorted(cues,t,side="right")-1
    timed=1.35+.1*narrow*(section>=1)
    previous_phase=(cues[section]-1e-7-289.)/(.705881*.5)
    previous_five=.5+.5*np.cos(2*np.pi*previous_phase/5.)
    previous=np.where(section<=1,1.35,1.35+.1*previous_five**6)
    u=np.clip((t-cues[section])/.7,0,1)
    transition=u**3*(10+u*(-15+6*u))
    authored=previous*(timed/previous)**transition
    u=np.clip((t-289.)/.5,0,1)
    early_fade=u**4*(35+u*(-84+u*(70-20*u)))
    early=t<297.
    first=np.where(early,.1*six*early_fade,.1*(five-narrow))
    second=np.where(early,0.,.1*(six-five))
    phase=np.asarray(d["cyclebank_phase"],dtype=float)
    if len(phase)!=len(frames):
        raise ValueError("CycleBank phase length mismatch")
    breath=.5+.5*np.cos(phase)
    u=np.clip((t-289.)/.75,0,1)
    fade=u**4*(35+u*(-84+u*(70-20*u)))
    correction=.1*(breath-six)*fade
    zoom=((authored+first)+second)+correction
    expected=np.asarray(score["frames"])[frames,4]
    errors={"generator":float(np.max(abs(authored-np.asarray(d["generator_zoom"])))),
            "replacement":float(np.max(abs(correction-np.asarray(d["cyclebank_replacement"])))),
            "zoom":float(np.max(abs(zoom-expected)))}
    if max(errors.values())>1e-12:
        raise ValueError(f"bridge replay mismatch: {errors}")
    print(json.dumps({"frames":len(frames),"max_errors":errors}))


if __name__=="__main__":main()
