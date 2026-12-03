"""Extract source-bound studio kick attack for the Chorus 2 zoom chain."""
import hashlib
import json
from pathlib import Path


ROOT=Path(__file__).resolve().parents[2]
DIR=ROOT/"docs/research/lateralus"


def main()->None:
    raw=(DIR/"chorus2-solo-camera.json").read_bytes()
    source=json.loads(raw)
    score=(DIR/"choreography-snapshot.json").read_bytes()
    if hashlib.sha256(score).hexdigest()!=source["reference_sha256"]:
        raise ValueError("reference score identity mismatch")
    chorus=source["chorus"]
    result={"version":1,"reference_sha256":source["reference_sha256"],"camera_source_sha256":hashlib.sha256(raw).hexdigest(),"bands_sha256":source["bands_sha256"],"fps":source["fps"],"first_frame":chorus["first_frame"],"end_frame_exclusive":chorus["end_frame_exclusive"],"kick_attack":chorus["kick_attack"],"scope":"Recorded studio kick attack; filter history begins at song start."}
    (DIR/"chorus2-zoom-inputs.json").write_text(json.dumps(result,separators=(",", ":"))+"\n",encoding="utf-8")
    print(f"captured {len(result['kick_attack'])} studio kick-attack frames")


if __name__=="__main__":
    main()
