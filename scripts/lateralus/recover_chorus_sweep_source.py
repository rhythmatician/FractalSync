"""Capture original chorus phase sweeps and verify early score replay."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def smooth7(x: float) -> float:
    x=max(0.0,min(1.0,x))
    return x**4*(35.0+x*(-84.0+x*(70.0-20.0*x)))


def main() -> None:
    raw=(DIR/"early-phase-components.json").read_bytes()
    source=json.loads(raw)
    score_raw=(DIR/"choreography-snapshot.json").read_bytes()
    if hashlib.sha256(score_raw).hexdigest()!=source["reference_sha256"]:
        raise ValueError("score identity mismatch")
    score=json.loads(score_raw)
    sweeps=source["chorus_sweeps"]
    first,end,fps=source["first_frame"],source["end_frame_exclusive"],source["fps"]
    if fps!=60 or len(sweeps)!=3:
        raise ValueError("chorus source shape mismatch")
    error=0.0
    for frame in range(first,end):
        time=frame/fps
        offset=sum(item["cycles"]*smooth7((time-item["start"])/(item["end"]-item["start"])) for item in sweeps)
        value=source["generator_phase"][frame-first]+source["prior_correction"][frame-first]+offset
        error=max(error,abs(value-score["frames"][frame][5]))
    if error>1e-12:
        raise ValueError(f"chorus phase replay mismatch: {error}")
    result={"version":1,"reference_sha256":source["reference_sha256"],"source_sha256":hashlib.sha256(raw).hexdigest(),"fps":fps,"first_frame":first,"end_frame_exclusive":end,"sweeps":sweeps,"shape":"septic_smoothstep","scope":"Original additive phase offsets persist after each sweep; frozen offline insert is separate.","max_reference_error":error}
    (DIR/"chorus-sweep-source.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(f"{len(sweeps)} chorus sweeps, {end-first} verified frames, max error {error:.3g}")


if __name__=="__main__":
    main()
