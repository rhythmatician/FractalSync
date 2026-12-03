"""Reproduce the original pinch and held-chord timed seed drifts."""
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def smooth(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x*x*x*(10.0+x*(-15.0+6.0*x))


def main() -> None:
    trace = json.loads((DIR / "choreography-pinch-held-c-components.json").read_bytes())
    spiral_bytes = (DIR / "choreography-live-spiral-c-components.json").read_bytes()
    score_bytes = (DIR / "choreography-snapshot.json").read_bytes()
    if hashlib.sha256(score_bytes).hexdigest() != trace["reference_sha256"] or hashlib.sha256(spiral_bytes).hexdigest() != trace["spiral_evidence_sha256"]:
        raise ValueError("score or spiral evidence identity mismatch")
    spiral = json.loads(spiral_bytes)
    signals = {entry["id"]: entry["values"] for entry in trace["signals"]}
    spiral_signals = {entry["id"]: entry["values"] for entry in spiral["signals"]}
    fps = trace["sample_rate_hz"]
    first, end = round(trace["start_seconds"]*fps), round(trace["end_seconds"]*fps)
    spiral_first = round(spiral["start_seconds"]*fps)
    weights = spiral_signals["blend_weight"]
    if len(signals["drift_re"]) != end-first or len(signals["drift_im"]) != end-first:
        raise ValueError("drift coverage mismatch")
    error = 0.0
    for i in range(end-first):
        frame = first+i
        time = frame/fps
        age = min(time, 531.0-1e-7)-517.05
        mix = smooth((time-531.0)/.7)
        weight = smooth(age/2.0)*(smooth(age/.7) if time < 531.0 else 1.0-mix)
        position = frame-spiral_first
        overlay = weights[position] if 0 <= position < len(weights) else 0.0
        pinch = complex(.007*math.sin(age*.62), .008*math.sin(age*.44))*weight*(1.0-overlay)
        held_age = max(time-531.0, 0.0)
        progress = max(0.0, min(1.0, (time-546.0)/18.25))
        exit_mix = progress*progress*(3.0-2.0*progress)
        held = complex(.005*math.sin(held_age*.64), .009*math.sin(held_age*.53))*mix*(1.0-exit_mix) if time >= 531.0 else 0j
        predicted = pinch+held
        actual = complex(signals["drift_re"][i], signals["drift_im"][i])
        error = max(error, abs(predicted-actual))
    if error > 1e-12:
        raise ValueError(f"drift mismatch: {error}")
    print(f"pinch and held drifts: {end-first} frames, max error {error:.3g}")


if __name__ == "__main__":
    main()
