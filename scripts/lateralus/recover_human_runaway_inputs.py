"""Build the source-bound Human runaway amplitude replay inputs."""
import hashlib
import json
from pathlib import Path


ROOT=Path(__file__).resolve().parents[2]
DIR=ROOT/"docs/research/lateralus"


def main()->None:
    score_raw=(DIR/"choreography-snapshot.json").read_bytes()
    spline_raw=(DIR/"human-seed-spline.json").read_bytes()
    release_raw=(DIR/"human-release-inputs.json").read_bytes()
    spline,release=json.loads(spline_raw),json.loads(release_raw)
    reference=hashlib.sha256(score_raw).hexdigest()
    if spline["reference_sha256"]!=reference or release["reference_sha256"]!=reference:
        raise ValueError("Human reference identity mismatch")
    score=json.loads(score_raw)
    start=complex(*spline["start"])
    previous=complex(*spline["endpoint_estimator"]["seed_samples"][-2])
    direction=(previous-start)/abs(previous-start)
    u=((400.95-1/60)-399)/1.95
    velocity=direction*.012*3*u*u/1.95
    first,split,end=399*60,round(400.95*60),round(401.35*60)
    if release["first_frame"]!=split or release["end_frame_exclusive"]!=end:
        raise ValueError("Human release clock mismatch")
    result={"version":1,"reference_sha256":reference,"spline_sha256":hashlib.sha256(spline_raw).hexdigest(),"release_sha256":hashlib.sha256(release_raw).hexdigest(),"fps":60,"first_frame":first,"release_first_frame":split,"end_frame_exclusive":end,"start":spline["start"],"endpoint":spline["end"],"release_velocity":[velocity.real,velocity.imag],"held_seed":[score["frames"][i][:2] for i in range(first,split)],"pre_runaway_seed":release["seed"],"scope":"Recorded studio baseline and pre-runaway release; tracker applied separately."}
    (DIR/"human-runaway-inputs.json").write_text(json.dumps(result,separators=(",", ":"))+"\n",encoding="utf-8")
    print(f"captured {split-first} held and {end-split} release frames")


if __name__=="__main__":
    main()
