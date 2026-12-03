"""Verify pinned studio Verse 1 wander clock/composition and capture response."""
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
SCORE=ROOT/"docs/research/lateralus/choreography-snapshot.json"

def main()->None:
    directory,output=map(Path,sys.argv[1:3])
    names=["verse1-wander-0.json","verse1-wander-019.json","verse1-wander-076.json","verse1-wander-frozen0.json","verse1-wander-frozen076.json","verse1-wander-curve.json","verse1-wander-all.json","verse1-magenta-both.json","chorus1-full-recovery-default.json"]
    raw=[(directory/n).read_bytes() for n in names];scores=[json.loads(v) for v in raw]
    if any(s["fps"]!=60 or len(s["frames"])!=33856 for s in scores):raise ValueError("frame clock mismatch")
    if hashlib.sha256(raw[-1]).hexdigest()!="dba11313a1198f6a128a2df9075bfa2f306b8cdc09db1553daf5cd075c39e4c6":raise ValueError("default generator identity mismatch")
    zero,quarter,double,frozen0,frozen1,curve,all_gains,both,default=[s["frames"] for s in scores]
    score_bytes=SCORE.read_bytes();approved=json.loads(score_bytes)["frames"]
    spans=[(5931,9160),(12213,13862)];arrays=[];affine=frozen=varied=interaction=reference=outside=0.
    for first,end in spans:
        values=[]
        for i in range(first,end):
            deriv=[(double[i][j]-zero[i][j])/.76 for j in range(2)];values.append(deriv)
            gain=.19+.19*math.sin(.2*i/60.)
            for j in range(2):
                affine=max(affine,abs(quarter[i][j]-(.75*zero[i][j]+.25*double[i][j])))
                varied=max(varied,abs(curve[i][j]-(default[i][j]+(gain-.38)*deriv[j])))
                reference=max(reference,abs(default[i][j]-approved[i][j]))
        arrays.append({"first_frame":first,"end_frame_exclusive":end,"derivative":values})
    for i in range(33856):
        inside=any(a<=i<b for a,b in spans)
        for j in range(10):
            frozen=max(frozen,abs(frozen1[i][j]-frozen0[i][j]))
            interaction=max(interaction,abs(all_gains[i][j]-(double[i][j]+both[i][j]-default[i][j])))
            if j>=2 or not inside:outside=max(outside,abs(double[i][j]-zero[i][j]),abs(curve[i][j]-default[i][j]))
    if max(affine,frozen,varied,interaction,reference,outside)>1e-12:raise ValueError(f"source mismatch {affine} {frozen} {varied} {interaction} {reference} {outside}")
    result={"version":1,"fps":60,"reference_sha256":hashlib.sha256(score_bytes).hexdigest(),"source_bands_sha256":"7a5b3a9c8fd6bbb297d824ef3782f237aa195b028fbd15c02b6f4da80e204884","reference_gain":.38,"spans":arrays,
            "probe_sha256":dict(zip(names,[hashlib.sha256(v).hexdigest() for v in raw])),"verification":{"affine":affine,"frozen":frozen,"varying":varied,"cyan_magenta_interaction":interaction,"reference":reference,"outside":outside},
            "scope":"Recorded studio source/path only; no certified lobe membership."}
    output.write_text(json.dumps(result,separators=(",", ":"))+"\n",encoding="utf-8")
    print(f"wander: affine {affine:.3g}, frozen {frozen:.3g}, varying {varied:.3g}, interaction {interaction:.3g}, reference {reference:.3g}")

if __name__=="__main__":main()
