"""Verify the authored Post 1 orbit with captured studio low RMS."""
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / "docs/research/lateralus/post1-orbit-inputs.json"
EVIDENCE = ROOT / "docs/research/lateralus/choreography-postchorus1-c-components.json"
SCORE = ROOT / "docs/research/lateralus/choreography-snapshot.json"


def orbit(time: float, low: float, gain: float = .09) -> complex:
    radius = .05+gain*low
    angle = .8*(time-168.97)
    return complex(-1.0+radius*math.cos(angle), radius*math.sin(angle))


def main() -> None:
    data, evidence = json.loads(INPUTS.read_bytes()), json.loads(EVIDENCE.read_bytes())
    score_bytes = SCORE.read_bytes()
    if hashlib.sha256(score_bytes).hexdigest() != data["reference_sha256"]:
        raise ValueError("reference score identity mismatch")
    if data["reference_sha256"] != evidence["reference_sha256"] or data["bands_sha256"] != evidence["bands_sha256"]:
        raise ValueError("studio feature identity mismatch")
    frames = json.loads(score_bytes)["frames"]
    first, end, fps = data["first_frame"], data["end_frame_exclusive"], data["fps"]
    if end-first != len(data["low"]):
        raise ValueError("low-band coverage mismatch")
    error = 0.0
    response = 0.0
    for i, low in enumerate(data["low"]):
        result = orbit((first+i)/fps, low)
        expected = complex(*frames[first+i][:2])
        error = max(error, abs(result-expected))
        response = max(response, abs(result-orbit((first+i)/fps, low, 0.0)))
    if error > 1e-12 or response <= 1e-8:
        raise ValueError(f"orbit verification failed: error={error}, response={response}")
    print(f"Post 1 orbit: {end-first} frames, max error {error:.3g}; low gain affects output")


if __name__ == "__main__":
    main()
