"""Verify Chorus 2 radial counterfactual across the full entrance."""
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def smooth(value: float) -> float:
    u = max(0.0, min(1.0, value))
    return u*u*u*(10.0+u*(-15.0+6.0*u))


def radial_delta(time: float, low: float) -> complex:
    age = time-231.02
    angle = 2.81+.14*math.sin(age*.22)
    m = complex(math.cos(angle), math.sin(angle))
    outward = (m-m*m)/2.0
    shore = outward/abs(outward)*(.105*low)
    exterior_angle = 2.82+.105*math.sin(age*.22)+.012*math.sin(age*1.55)
    direction = complex(math.cos(exterior_angle), math.sin(exterior_angle))
    base = 1.034*direction
    extra = .012*max(0.0, min(1.0, low/1.5))*direction
    exterior = extra/2.0-((base+extra)**2-base**2)/4.0
    lean = smooth((age-.47)/.33)
    return ((1.0-lean)*shore+lean*exterior)*smooth(age/.7)


def main() -> None:
    data = json.loads((DIR / "chorus2-radial-inputs.json").read_bytes())
    evidence = json.loads((DIR / "choreography-chorus2-c-components.json").read_bytes())
    score_bytes = (DIR / "choreography-snapshot.json").read_bytes()
    if hashlib.sha256(score_bytes).hexdigest() != data["reference_sha256"] or data["reference_sha256"] != evidence["reference_sha256"] or data["bands_sha256"] != evidence["source_bands_sha256"]:
        raise ValueError("score or studio band identity mismatch")
    for name in ("base", "radial"):
        if data["historical_replay_sha256"][name] != evidence["historical_replay_sha256"][name]:
            raise ValueError(f"historical replay identity mismatch: {name}")
    first, end, fps = data["first_frame"], data["end_frame_exclusive"], data["fps"]
    if len(data["samples"]) != end-first:
        raise ValueError("radial input coverage mismatch")
    error = max(abs(radial_delta((first+i)/fps, row["low_smoothed"])-complex(*row["delta"])) for i, row in enumerate(data["samples"]))
    if error > 1e-12:
        raise ValueError(f"radial diagnostic mismatch: {error}")
    print(f"Chorus 2 radial entry: {end-first} frames, max error {error:.3g}")


if __name__ == "__main__":
    main()
