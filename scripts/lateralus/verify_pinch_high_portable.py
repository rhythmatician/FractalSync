"""Verify high-band pinch seed motion through the recorded spiral release."""
# Independent offline audit; Rust authority: runtime-core/src/choreography_pinch_seed_high.rs.
# Registered diagnostic scope: shared/architecture_mirrors.json.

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
    data = json.loads((DIR / "pinch-high-inputs.json").read_bytes())
    trace = json.loads((DIR / "choreography-pinch-held-c-components.json").read_bytes())
    spiral_bytes = (DIR / "choreography-live-spiral-c-components.json").read_bytes()
    score = (DIR / "choreography-snapshot.json").read_bytes()
    if hashlib.sha256(score).hexdigest() != data["reference_sha256"] or trace["reference_sha256"] != data["reference_sha256"] or trace["source_bands_sha256"] != data["bands_sha256"]:
        raise ValueError("score or feature identity mismatch")
    if hashlib.sha256(spiral_bytes).hexdigest() != data["spiral_evidence_sha256"] or trace["spiral_evidence_sha256"] != data["spiral_evidence_sha256"]:
        raise ValueError("spiral evidence identity mismatch")
    spiral = json.loads(spiral_bytes)
    signals = {row["id"]: row["values"] for row in trace["signals"]}
    spiral_signals = {row["id"]: row["values"] for row in spiral["signals"]}
    first, end, fps = data["first_frame"], data["end_frame_exclusive"], data["fps"]
    if len(data["high"]) != end-first:
        raise ValueError("high-band coverage mismatch")
    spiral_first = round(spiral["start_seconds"]*fps)
    weights = spiral_signals["blend_weight"]
    multiplier = 1-cmath.sqrt(1-4*complex(-.745, .113))
    rate = -2/(multiplier*(1-multiplier))
    magenta = 1j*rate.conjugate()/abs(rate)
    error = 0.0
    for i, high in enumerate(data["high"]):
        frame = first+i
        offset = frame-spiral_first
        overlay = weights[offset] if 0 <= offset < len(weights) else 0.0
        time = frame/fps
        age = time-517.05
        incoming = smooth(age/2.0)*smooth(age/.7)
        outgoing = 1.0-smooth((time-531.0)/.7) if time >= 531.0 else 1.0
        predicted = magenta*(.003*high)*incoming*outgoing*(1.0-overlay)
        actual = complex(signals["high_re"][i], signals["high_im"][i])
        error = max(error, abs(predicted-actual))
    if error > 1e-12:
        raise ValueError(f"pinch high-band response mismatch: {error}")
    print(f"pinch high-band response: {end-first} frames, max error {error:.3g}")


if __name__ == "__main__":
    main()
