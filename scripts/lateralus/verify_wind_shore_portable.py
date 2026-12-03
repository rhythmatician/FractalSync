"""Verify the original audio-shaped wind shore under its spiral overlay."""
import cmath
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def smooth(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x*x*x*(10.0+x*(-15.0+6.0*x))


def main() -> None:
    data = json.loads((DIR / "wind-heading-inputs.json").read_bytes())
    trace = json.loads((DIR / "choreography-wind-c-components.json").read_bytes())
    spiral_bytes = (DIR / "choreography-live-spiral-c-components.json").read_bytes()
    score = (DIR / "choreography-snapshot.json").read_bytes()
    if hashlib.sha256(score).hexdigest() != data["reference_sha256"] or trace["reference_sha256"] != data["reference_sha256"] or trace["source_bands_sha256"] != data["bands_sha256"]:
        raise ValueError("score or band identity mismatch")
    if hashlib.sha256(spiral_bytes).hexdigest() != trace["spiral_evidence_sha256"]:
        raise ValueError("spiral evidence identity mismatch")
    spiral = json.loads(spiral_bytes)
    signals = {entry["id"]: entry["values"] for entry in trace["signals"]}
    spiral_signals = {entry["id"]: entry["values"] for entry in spiral["signals"]}
    first, end, fps = data["first_frame"], data["end_frame_exclusive"], data["fps"]
    spiral_first = round(spiral["start_seconds"]*fps)
    weights = spiral_signals["blend_weight"]
    if len(data["smoothed_mid_high"]) != end-first or len(signals["shore_re"]) != end-first:
        raise ValueError("wind source coverage mismatch")
    error = 0.0
    for i, (mid, high) in enumerate(data["smoothed_mid_high"]):
        frame = first+i
        time = frame/fps
        age = max(0.0, time-483.21)
        route = smooth(age/(499.68-483.21))
        angle = .78+2.22*route+.24*(mid-high)
        multiplier = cmath.exp(1j*angle)
        shore = multiplier/2.0-multiplier*multiplier/4.0
        wind = smooth(age/1.25)
        settle = smooth((time-483.55)/5.35)
        offset = frame-spiral_first
        if not 0 <= offset < len(weights):
            raise ValueError("spiral blend coverage mismatch")
        predicted = shore*wind*(1.0-settle)*(1.0-weights[offset])
        actual = complex(signals["shore_re"][i], signals["shore_im"][i])
        error = max(error, abs(predicted-actual))
    if error > 1e-12:
        raise ValueError(f"wind shore mismatch: {error}")
    print(f"wind shore: {end-first} frames, max error {error:.3g}")


if __name__ == "__main__":
    main()
