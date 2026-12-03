"""Verify and capture the original pre-approach Chorus 1 camera kick."""
import hashlib
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
DIR=ROOT/"docs/research/lateralus"
BANDS="7a5b3a9c8fd6bbb297d824ef3782f237aa195b028fbd15c02b6f4da80e204884"
GENERATOR="dba11313a1198f6a128a2df9075bfa2f306b8cdc09db1553daf5cd075c39e4c6"

def main()->None:
    bands_path,generator_path,output_path=map(Path,sys.argv[1:4])
    bands= bands_path.read_bytes(); generator=generator_path.read_bytes()
    if hashlib.sha256(bands).hexdigest()!=BANDS or hashlib.sha256(generator).hexdigest()!=GENERATOR:
        raise ValueError("studio bands or original generator identity mismatch")
    camera=json.loads((DIR/"chorus1-camera-components.json").read_bytes())
    opening=json.loads((DIR/"opening-camera-components.json").read_bytes())
    generated=json.loads(generator)["frames"]
    first,end=9046,9351
    body=pulse=0.;attack=[]
    for i,row in enumerate(bands.splitlines()):
        low=float(row.split()[0]);body+=(low-body)*.09
        hit=max(0.,min(1.,(low-body-.09)/.62));pulse=max(hit,.84*pulse)
        if first<=i<end:attack.append(pulse)
    if len(attack)!=end-first:raise ValueError("incomplete studio input")
    prior=camera["approach"]["prior_camera"]; prior_first=camera["approach"]["first_frame"]
    opening_by_frame={r["frame"]:r for r in opening["frames"]}
    error=max(abs(generated[i][4]-(opening_by_frame[i]["final_zoom"] if i<prior_first else prior[i-prior_first][2])) for i in range(first,end))
    if error>1e-12:raise ValueError(f"pre-approach zoom mismatch {error}")
    artifact={"version":1,"fps":60,"reference_sha256":camera["reference_sha256"],"bands_sha256":BANDS,"generator_sha256":GENERATOR,"first_frame":first,"end_frame_exclusive":end,"kick_attack":attack,"verification":{"max_prior_zoom_error":error},"scope":"Recorded studio kick; apply original kick multiplier before later geometric approach."}
    output_path.write_text(json.dumps(artifact,separators=(",", ":"))+"\n",encoding="utf-8")
    print(f"Chorus 1 generator/approach: {len(attack)} frames, max error {error:.3g}")

if __name__=="__main__":main()
