"""Capture the bound pre-runaway seed used by the Human release."""
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def main() -> None:
    path=Path(sys.argv[1])
    raw=path.read_bytes()
    evidence=json.loads((DIR/"choreography-human-full-c-components.json").read_bytes())
    expected=evidence["historical_snapshot_sha256"]["lateralus-human-before-runaway.json"]
    if hashlib.sha256(raw).hexdigest()!=expected:
        raise ValueError("historical pre-runaway identity mismatch")
    frames=json.loads(raw)["frames"]
    first,end=24057,24081
    if len(frames)<end:
        raise ValueError("pre-runaway coverage mismatch")
    result={"version":1,"reference_sha256":evidence["reference_sha256"],"source_sha256":expected,"fps":60,"first_frame":first,"end_frame_exclusive":end,"seed":[frames[i][:2] for i in range(first,end)],"scope":"Original pre-runaway studio seed; phase/camera are separate."}
    (DIR/"human-release-inputs.json").write_text(json.dumps(result,separators=(",",":"))+"\n",encoding="utf-8")
    print(f"captured {end-first} pre-runaway seed frames")


if __name__=="__main__":
    main()
