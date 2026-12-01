"""Verify the intro orbit and studio crash clock from captured inputs."""
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def smooth7(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x**4*(35.0+x*(-84.0+x*(70.0-20.0*x)))


def seed(time: float, low: float, crash_time: float, gain: float = .19) -> complex:
    swell = crash_time-.62
    arrival = swell+.24
    brake = arrival-1.20
    u = max(0.0, min(1.0, (time-brake)/1.20))
    orbital = time if time < brake else brake+1.20*(u+u**4*(15.0-39.0*u+34.0*u*u-10.0*u**3))
    angle = 1.06+(math.pi-1.06)*orbital/arrival
    approach = smooth7((time-(swell-.28))/.52)
    radius = 1.88+gain*low/1.5
    clearance = .06*smooth7(time-swell+2.2)*(1.0-smooth7((time-swell+.12)/.36))
    if time >= arrival:
        return complex(-1.7, 0.0)
    return (radius+(1.7-radius)*approach)*complex(math.cos(angle), math.sin(angle))+complex(0.0, clearance)


def main() -> None:
    data = json.loads((DIR / "intro-orbit-inputs.json").read_bytes())
    evidence = json.loads((DIR / "choreography-opening-c-components.json").read_bytes())
    raw = (DIR / "choreography-snapshot.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != data["reference_sha256"] or data["reference_sha256"] != evidence["reference_sha256"] or data["bands_sha256"] != evidence["source_bands_sha256"]:
        raise ValueError("score or band identity mismatch")
    frames = json.loads(raw)["frames"]
    fps, start = data["fps"], data["crash_scan_first_frame"]
    scan = data["crash_scan"]
    crash = next(i for i in range(73*fps, 75*fps) if scan[i-start][1] > .38 and scan[i-start][0] > .48 and scan[i-start][1]-scan[i-start-3][1] > .12)
    if crash != data["crash_frame"] or len(data["low"]) != data["end_frame_exclusive"]:
        raise ValueError("crash or orbit input coverage mismatch")
    error = max(abs(seed(i/fps, low, crash/fps)-complex(*frames[i][:2])) for i, low in enumerate(data["low"]))
    if error > 1e-12:
        raise ValueError(f"intro orbit mismatch: {error}")
    print(f"intro orbit: {len(data['low'])} frames, error {error:.3g}; crash at {crash/fps:.6f}s")


if __name__ == "__main__":
    main()
