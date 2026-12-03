"""Verify the stable Chorus 2 exterior-cardioid seed formula."""
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def seed(time: float, low: float, radius_gain: float = .012) -> complex:
    age = time-231.02
    angle = 2.82+.105*math.sin(age*.22)+.012*math.sin(age*1.55)
    radius = 1.034+radius_gain*max(0.0, min(1.0, low/1.5))
    multiplier = radius*complex(math.cos(angle), math.sin(angle))
    return multiplier/2.0-multiplier*multiplier/4.0


def main() -> None:
    data = json.loads((DIR / "chorus2-exterior-input.json").read_bytes())
    evidence = json.loads((DIR / "choreography-chorus2-c-components.json").read_bytes())
    score_bytes = (DIR / "choreography-snapshot.json").read_bytes()
    if hashlib.sha256(score_bytes).hexdigest() != data["reference_sha256"] or evidence["reference_sha256"] != data["reference_sha256"] or evidence["source_bands_sha256"] != data["bands_sha256"]:
        raise ValueError("score or band identity mismatch")
    frames = json.loads(score_bytes)["frames"]
    first, end, fps = data["first_frame"], data["end_frame_exclusive"], data["fps"]
    if len(data["low_smoothed"]) != end-first:
        raise ValueError("studio signal coverage mismatch")
    error = changed = 0.0
    for i, low in enumerate(data["low_smoothed"]):
        t = (first+i)/fps
        actual = seed(t, low)
        error = max(error, abs(actual-complex(*frames[first+i][:2])))
        changed = max(changed, abs(actual-seed(t, low, 0.0)))
    if error > 1e-12 or changed <= 1e-8:
        raise ValueError(f"exterior seed verification failed: {error}, {changed}")
    print(f"Chorus 2 exterior: {end-first} frames, max error {error:.3g}; radius gain affects output")


if __name__ == "__main__":
    main()
