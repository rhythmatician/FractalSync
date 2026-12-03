"""Verify rest gain plus Verse 2 routing against full generator replays."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
DIR=ROOT/"docs/research/lateralus"

def main()->None:
    folder,output=map(Path,sys.argv[1:3])
    names=["chorus1-full-recovery-default.json","verse-rest-0.json","verse-rest-012.json","verse2-rest-route-0.json","verse2-rest-route-006.json","verse2-rest-route-012.json","verse2-rest-route-probe.json"]
    raw=[(folder/n).read_bytes() for n in names];default,r0,r12,b0,b06,b12=[np.asarray(json.loads(x)["frames"],dtype=float) for x in raw[:6]]
    if hashlib.sha256(raw[0]).hexdigest()!="dba11313a1198f6a128a2df9075bfa2f306b8cdc09db1553daf5cd075c39e4c6":raise ValueError("default generator mismatch")
    if any(x.shape!=(33856,10) for x in (default,r0,r12,b0,b06,b12)):raise ValueError("frame clock mismatch")
    reference_bytes=(DIR/"choreography-snapshot.json").read_bytes();approved=np.asarray(json.loads(reference_bytes)["frames"],dtype=float)
    route_delta=b06-default;combined_delta=b12-default
    interaction=float(np.max(abs((b12-b0)-(r12-r0))))
    outside=max(float(np.max(abs(route_delta[:10721]))),float(np.max(abs(route_delta[12213:]))),float(np.max(abs(route_delta[:,2:]))))
    reference=float(np.max(abs(default[10721:12213,:2]-approved[10721:12213,:2])))
    if max(interaction,outside,reference)>1e-12:raise ValueError(f"route/rest mismatch {interaction} {outside} {reference}")
    result={"version":1,"fps":60,"reference_sha256":hashlib.sha256(reference_bytes).hexdigest(),"rest_source_sha256":hashlib.sha256((DIR/"verse-rest-gain-inputs.json").read_bytes()).hexdigest(),
            "routing":json.loads(raw[-1]),"first_frame":10721,"end_frame_exclusive":12269,"route_end_frame_exclusive":12213,
            "route_delta":route_delta[10721:12213,:2].tolist(),"combined_delta":combined_delta[10721:12269,:2].tolist(),
            "probe_sha256":dict(zip(names,[hashlib.sha256(x).hexdigest() for x in raw])),"verification":{"interaction":interaction,"route_outside":outside,"approved_reference":reference},
            "scope":"Pinned studio paths; other edits to authored routes or period logic remain separate."}
    output.write_text(json.dumps(result,separators=(",", ":"))+"\n",encoding="utf-8")
    print(f"Verse 2/rest composition: interaction {interaction:.3g}, route outside {outside:.3g}, reference {reference:.3g}")

if __name__=="__main__":main()
