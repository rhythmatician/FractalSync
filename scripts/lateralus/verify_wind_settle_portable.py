"""Replay the authored wind-to-spiral settle under its recorded overlay."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = ROOT / "docs/research/lateralus"
WIND = DIRECTORY / "choreography-wind-c-components.json"
SPIRAL = DIRECTORY / "choreography-live-spiral-c-components.json"
SCORE = DIRECTORY / "choreography-snapshot.json"
TERMS = ("saw", "shore", "cyan", "magenta", "settle", "spiral")


def smooth(value: float) -> float:
    x = max(0.0, min(1.0, value))
    return x*x*x*(10.0+x*(-15.0+6.0*x))


def settle(time: float) -> complex:
    progress = smooth((time-483.55)/5.35)
    return complex(-.745, .113)*progress + complex(0.0, .42*4.0*progress*(1.0-progress))


def main() -> None:
    data = json.loads(WIND.read_bytes())
    spiral_bytes, score_bytes = SPIRAL.read_bytes(), SCORE.read_bytes()
    if hashlib.sha256(score_bytes).hexdigest() != data["reference_sha256"]:
        raise ValueError("reference score identity mismatch")
    if hashlib.sha256(spiral_bytes).hexdigest() != data["spiral_evidence_sha256"]:
        raise ValueError("spiral evidence identity mismatch")
    spiral = json.loads(spiral_bytes)
    if spiral["reference_sha256"] != data["reference_sha256"]:
        raise ValueError("spiral reference mismatch")
    frames = json.loads(score_bytes)["frames"]
    fps = data["sample_rate_hz"]
    first, end = round(data["start_seconds"]*fps), round(data["end_seconds"]*fps)
    signals = {entry["id"]: entry["values"] for entry in data["signals"]}
    spiral_signals = {entry["id"]: entry["values"] for entry in spiral["signals"]}
    weights = spiral_signals["blend_weight"]
    if len(weights) < end-first or any(len(signals[term+axis]) != end-first for term in TERMS for axis in ("_re", "_im")):
        raise ValueError("wind component coverage mismatch")
    seed_error = settle_error = 0.0
    for frame in range(first, end):
        i = frame-first
        point = complex(sum(signals[term+"_re"][i] for term in TERMS), sum(signals[term+"_im"][i] for term in TERMS))
        seed_error = max(seed_error, abs(point-complex(*frames[frame][:2])))
        recorded = complex(signals["settle_re"][i], signals["settle_im"][i])
        settle_error = max(settle_error, abs(recorded-settle(frame/fps)*(1.0-weights[i])))
    if max(seed_error, settle_error) > 1e-12:
        raise ValueError(f"wind replay mismatch: seed={seed_error}, settle={settle_error}")
    print(f"wind seed: {end-first} frames, seed error {seed_error:.3g}, settle error {settle_error:.3g}")


if __name__ == "__main__":
    main()
