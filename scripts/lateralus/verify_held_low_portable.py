"""Verify both held-chord low-band seed responses and their handoffs."""
# Independent offline audit; Rust authority: runtime-core/src/choreography_pinch_held_drift.rs, runtime-core/src/model_io.rs.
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
    data = json.loads((DIR / "held-low-inputs.json").read_bytes())
    trace = json.loads((DIR / "choreography-pinch-held-c-components.json").read_bytes())
    raw = (DIR / "choreography-snapshot.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != data["reference_sha256"] or trace["reference_sha256"] != data["reference_sha256"] or trace["source_bands_sha256"] != data["bands_sha256"]:
        raise ValueError("score or studio feature identity mismatch")
    signals = {entry["id"]: entry["values"] for entry in trace["signals"]}
    first, end, fps = data["first_frame"], data["end_frame_exclusive"], data["fps"]
    if len(data["low"]) != end-first:
        raise ValueError("low-band coverage mismatch")
    trace_first = round(trace["start_seconds"]*fps)
    multiplier = 1-cmath.sqrt(1-4*complex(-.745, .113))
    rate = -2/(multiplier*(1-multiplier))
    cyan = rate.conjugate()/abs(rate)
    errors = [0.0, 0.0]
    for i, low in enumerate(data["low"]):
        frame = first+i
        time = frame/fps
        progress = max(0.0, min(1.0, (time-546.0)/18.25))
        exit_mix = progress*progress*(3.0-2.0*progress)
        weight = smooth((time-531.0)/.7)*(1.0-exit_mix)
        predicted = (cyan*(.013*low)*weight, 1j*cyan*(.008*(1.0-low/1.5))*weight)
        for j, name in enumerate(("cyan", "magenta")):
            offset = frame-trace_first
            actual = complex(signals[name+"_re"][offset], signals[name+"_im"][offset])
            errors[j] = max(errors[j], abs(predicted[j]-actual))
    if max(errors) > 1e-12:
        raise ValueError(f"held low-band response mismatch: {errors}")
    print(f"held low-band responses: {end-first} frames, cyan error {errors[0]:.3g}, magenta error {errors[1]:.3g}")


if __name__ == "__main__":
    main()
