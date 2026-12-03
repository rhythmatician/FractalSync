"""Capture the affine source response of the original Verse 1 cyan gain.

Arguments: zero, quarter, default, double-gain replays, output.
Generate replays with FRACTALSYNC_VERSE1_CYAN_GAIN set to 0, 0.24, 0.48 and 0.96,
respectively, using the hash-pinned inputs from verse1-prechorus-seed-recovery.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
SCORE=ROOT/"docs/research/lateralus/choreography-snapshot.json"

def main()->None:
    paths=list(map(Path,sys.argv[1:6]));raw=[p.read_bytes() for p in paths[:4]]
    expected_default="dba11313a1198f6a128a2df9075bfa2f306b8cdc09db1553daf5cd075c39e4c6"
    if hashlib.sha256(raw[2]).hexdigest()!=expected_default:
        raise ValueError("default generator replay identity mismatch")
    zero,quarter,default,double=[json.loads(v) for v in raw]
    score_bytes=SCORE.read_bytes();score=json.loads(score_bytes)
    if any(x["fps"]!=60 or len(x["frames"])!=33856 for x in (zero,quarter,default,double,score)):
        raise ValueError("incompatible score clocks")
    spans=[(5931,9160),(12213,13862)];responses=[];affine=reference=nonseed=0.
    for first,end in spans:
        values=[]
        for i in range(first,end):
            z,d,h=zero["frames"][i],default["frames"][i],double["frames"][i]
            affine=max(affine,max(abs((z[j]+h[j])/2-d[j]) for j in range(10)),max(abs(0.75*z[j]+0.25*h[j]-quarter["frames"][i][j]) for j in range(10)))
            reference=max(reference,max(abs(d[j]-score["frames"][i][j]) for j in range(2)))
            nonseed=max(nonseed,max(abs(h[j]-z[j]) for j in range(2,10)))
            values.append([(h[j]-z[j])/0.96 for j in range(2)])
        responses.append({"first_frame":first,"end_frame_exclusive":end,"derivative":values})
    outside=max(abs(double["frames"][i][j]-zero["frames"][i][j]) for i in range(33856) if not any(first<=i<end for first,end in spans) for j in range(10))
    if max(affine,reference,nonseed,outside)>1e-12:
        raise ValueError(f"source replay mismatch: {affine}, {reference}, {nonseed}, {outside}")
    result={"version":1,"fps":60,"reference_sha256":hashlib.sha256(score_bytes).hexdigest(),
            "source_bands_sha256":"7a5b3a9c8fd6bbb297d824ef3782f237aa195b028fbd15c02b6f4da80e204884",
            "replay_sha256":[hashlib.sha256(v).hexdigest() for v in raw],"reference_gain":0.48,"spans":responses,
            "verification":{"max_affine_error":affine,"max_reference_error":reference,"max_nonseed_difference":nonseed,"max_outside_difference":outside},
            "scope":"Recorded studio feature/path response; constant gain only. Frozen source-time joins require separate work before keyframes."}
    paths[4].write_text(json.dumps(result,separators=(",", ":"))+"\n",encoding="utf-8")
    print(f"Verse 1 cyan source: {sum(b-a for a,b in spans)} frames, affine {affine:.3g}, reference {reference:.3g}")

if __name__=="__main__":main()
