"""Verify current/frozen-source probes and a varying-gain generator replay.

Arguments are the local live-setlist directory and a small output JSON.
These input generator replays contain studio-derived frames, not audio.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/"docs/research/lateralus/verse1-cyan-gain-inputs.json"

def main()->None:
    directory,output=map(Path,sys.argv[1:3])
    names=["verse1-cyan-current0.json","verse1-cyan-current96.json","verse1-cyan-frozen0.json","verse1-cyan-frozen96.json","verse1-cyan-gain-0.json","verse1-cyan-gain-0.96.json","verse1-cyan-curve.json","chorus1-full-recovery-default.json"]
    raw=[(directory/n).read_bytes() for n in names]
    scores=[json.loads(v) for v in raw]
    if any(s["fps"]!=60 or len(s["frames"])!=33856 for s in scores):raise ValueError("frame clock mismatch")
    c0,c1,f0,f1,z0,z1,curve,default=[s["frames"] for s in scores]
    source_bytes=SOURCE.read_bytes();source=json.loads(source_bytes)
    if hashlib.sha256(raw[-1]).hexdigest()!=source["replay_sha256"][2]:raise ValueError("default replay identity mismatch")
    frozen=split=varying=outside=0.
    for i in range(33856):
        for j in range(10):
            frozen=max(frozen,abs(f1[i][j]-f0[i][j]))
            split=max(split,abs((c1[i][j]-c0[i][j])+(f1[i][j]-f0[i][j])-(z1[i][j]-z0[i][j])))
            if j>=2 or not any(span["first_frame"]<=i<span["end_frame_exclusive"] for span in source["spans"]):outside=max(outside,abs(curve[i][j]-default[i][j]))
    for span in source["spans"]:
        for j,d in enumerate(span["derivative"]):
            i=span["first_frame"]+j;gain=.24+.24*math.sin(.2*i/60.)
            for k in range(2):varying=max(varying,abs(curve[i][k]-(default[i][k]+(gain-.48)*d[k])))
    if max(frozen,split,varying,outside)>1e-12:raise ValueError(f"source-clock mismatch {frozen} {split} {varying} {outside}")
    result={"version":1,"source_sha256":hashlib.sha256(source_bytes).hexdigest(),"reference_sha256":source["reference_sha256"],
            "probe_sha256":dict(zip(names,[hashlib.sha256(v).hexdigest() for v in raw])),"fixed_view_max_difference":frozen,
            "split_max_error":split,"varying_gain_max_error":varying,"outside_max_error":outside,"varying_gain":"0.24 + 0.24 sin(0.2 t)",
            "scope":"Recorded studio source and its fixed paths only; edited paths or other performances require fresh verification."}
    output.write_text(json.dumps(result,separators=(",", ":"))+"\n",encoding="utf-8")
    print(f"Verse 1 source clock: frozen {frozen:.3g}, split {split:.3g}, varying {varying:.3g}")

if __name__=="__main__":main()
