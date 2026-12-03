"""Capture capped rest-bend response from original studio generator probes."""
import hashlib
import json
import math
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
SCORE=ROOT/"docs/research/lateralus/choreography-snapshot.json"

def main()->None:
    folder,output=map(Path,sys.argv[1:3])
    names=["verse-rest-0.json","verse-rest-003.json","verse-rest-012.json","verse-rest-frozen0.json","verse-rest-frozen012.json","verse-rest-curve.json","verse-rest-combined.json","verse1-artic-all.json","chorus1-full-recovery-default.json"]
    raw=[(folder/n).read_bytes() for n in names];scores=[json.loads(v) for v in raw]
    if any(s["fps"]!=60 or len(s["frames"])!=33856 for s in scores):raise ValueError("frame clock mismatch")
    if hashlib.sha256(raw[-1]).hexdigest()!="dba11313a1198f6a128a2df9075bfa2f306b8cdc09db1553daf5cd075c39e4c6":raise ValueError("default generator mismatch")
    zero,quarter,double,frozen0,frozen1,curve,combined,other,default=[np.asarray(s["frames"],dtype=float) for s in scores]
    score_bytes=SCORE.read_bytes();approved=np.asarray(json.loads(score_bytes)["frames"],dtype=float)
    specs=[(6714,7496,124.92-111.9),(11502,11577,192.94-191.7),(12207,12269,204.47-203.45)]
    spans=[];reference=varied=high=0.
    for first,end,duration in specs:
        i=np.arange(first,end);unit=(quarter[i,:2]-zero[i,:2])/(.03*duration)
        gain=.03+.03*np.sin(.2*i/60.)
        varied=max(varied,float(np.max(abs(curve[i,:2]-(zero[i,:2]+unit*np.minimum(gain*duration,.65)[:,None])))))
        high=max(high,float(np.max(abs(double[i,:2]-(zero[i,:2]+unit*min(.12*duration,.65))))))
        reference=max(reference,float(np.max(abs(default[i,:2]-approved[i,:2]))))
        spans.append({"first_frame":first,"end_frame_exclusive":end,"duration":duration,"unit_response":unit.tolist()})
    frozen=float(np.max(abs(frozen1-frozen0)));interaction=float(np.max(abs((combined-double-other+default)[:,:2])))
    outside=float(np.max(abs((double-zero)[:,2:])))
    for first,end in ((0,6714),(7496,11502),(11577,12207),(12269,33856)):
        outside=max(outside,float(np.max(abs((double-zero)[first:end,:2]))))
    if max(reference,varied,high,frozen,interaction,outside)>1e-12:raise ValueError(f"rest source mismatch {reference} {varied} {high} {frozen} {interaction} {outside}")
    result={"version":1,"fps":60,"reference_sha256":hashlib.sha256(score_bytes).hexdigest(),"source_bands_sha256":"7a5b3a9c8fd6bbb297d824ef3782f237aa195b028fbd15c02b6f4da80e204884","reference_gain":.06,"cap":.65,"spans":spans,
            "probe_sha256":dict(zip(names,[hashlib.sha256(x).hexdigest() for x in raw])),"verification":{"reference":reference,"varying":varied,"high":high,"frozen":frozen,"verse1_interaction":interaction,"outside":outside},
            "scope":"Recorded studio source/path; Verse 2 rerouting composition not yet verified."}
    output.write_text(json.dumps(result,separators=(",", ":"))+"\n",encoding="utf-8")
    print(f"rest source: reference {reference:.3g}, varying {varied:.3g}, cap {high:.3g}, frozen {frozen:.3g}, interaction {interaction:.3g}")

if __name__=="__main__":main()
