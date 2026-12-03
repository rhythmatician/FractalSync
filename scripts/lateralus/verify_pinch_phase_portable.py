"""Verify the authored pinch/outro phase against the approved studio score."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs/research/lateralus/pinch-phase-inputs.json"
EVIDENCE = ROOT / "docs/research/lateralus/pinch-outro-phase-components.json"
SCORE = ROOT / "docs/research/lateralus/choreography-snapshot.json"


def smooth(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x*x*x*(10.0+x*(-15.0+6.0*x))


def phase(t: float, low: float, mid: float) -> float:
    if t < 531.0:
        age = t - 517.05
        previous = .58 + .025 * mid
        target = .58 + .15 * mid * smooth(age / 2.0)
        blend = smooth(age / .7)
    else:
        previous = .58 + .15 * mid
        target = .03 + .18 * low + .36 * mid
        blend = smooth((t - 531.0) / .7)
    return previous + (target - previous) * blend + 18.5


def main() -> None:
    data = json.loads(DATA.read_bytes())
    evidence = json.loads(EVIDENCE.read_bytes())
    score_bytes = SCORE.read_bytes()
    if hashlib.sha256(score_bytes).hexdigest() != data["reference_sha256"]:
        raise ValueError("reference score identity mismatch")
    for key in ("reference_sha256", "bands_sha256", "fps", "first_frame", "end_frame_exclusive"):
        if data[key] != evidence[key]:
            raise ValueError(f"input evidence mismatch: {key}")
    score = json.loads(score_bytes)
    first, end, fps = data["first_frame"], data["end_frame_exclusive"], data["fps"]
    if len(data["low_mid"]) != end-first:
        raise ValueError("input coverage mismatch")
    actual = [phase((first+i)/fps, low, mid) for i, (low, mid) in enumerate(data["low_mid"])]
    expected = [frame[5] for frame in score["frames"][first:end]]
    error = max(abs(a-b) for a, b in zip(actual, expected))
    if error > 1e-12:
        raise ValueError(f"phase mismatch: {error}")
    print(f"pinch/outro phase: {len(actual)} frames, maximum error {error:.3g}")


if __name__ == "__main__":
    main()
