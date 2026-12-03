"""Verify original Human release and its one-sided source derivatives."""
import hashlib
import json
from pathlib import Path


ROOT=Path(__file__).resolve().parents[2]
DIR=ROOT/"docs/research/lateralus"


def smooth7(x:float)->float:
    x=max(0.0,min(1.0,x))
    return x**4*(35.0+x*(-84.0+x*(70.0-20.0*x)))


def main()->None:
    data=json.loads((DIR/"human-runaway-inputs.json").read_bytes())
    spline_raw=(DIR/"human-seed-spline.json").read_bytes()
    release_raw=(DIR/"human-release-inputs.json").read_bytes()
    score_raw=(DIR/"choreography-snapshot.json").read_bytes()
    if hashlib.sha256(score_raw).hexdigest()!=data["reference_sha256"] or hashlib.sha256(spline_raw).hexdigest()!=data["spline_sha256"] or hashlib.sha256(release_raw).hexdigest()!=data["release_sha256"]:
        raise ValueError("Human source identity mismatch")
    spline=json.loads(spline_raw);frames=json.loads(score_raw)["frames"]
    start=complex(*data["start"]);endpoint=complex(*data["endpoint"]);velocity=complex(*data["release_velocity"])
    left_velocity=complex(*spline["end_velocity"]);left_acceleration=complex(*spline["end_acceleration"])
    endpoint_error=abs(endpoint-complex(*frames[data["release_first_frame"]][:2]))
    error=0.0
    for i,prior in enumerate(data["pre_runaway_seed"]):
        dt=(data["release_first_frame"]+i)/data["fps"]-400.95
        candidate=endpoint+velocity*dt
        value=candidate+(complex(*prior)-candidate)*smooth7(dt/.4)
        actual=complex(*frames[data["release_first_frame"]+i][:2])
        error=max(error,abs(value-actual))
    if max(endpoint_error,error)>1e-12:
        raise ValueError(f"Human release mismatch: {endpoint_error}, {error}")
    print(f"Human release: {len(data['pre_runaway_seed'])} frames, error {error:.3g}; endpoint velocity jump {abs(velocity-left_velocity):.6g}, acceleration jump {abs(left_acceleration):.6g}")


if __name__=="__main__":
    main()
