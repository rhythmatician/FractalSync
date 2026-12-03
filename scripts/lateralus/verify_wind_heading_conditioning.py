"""Audit the strict repelling threshold for the wind shore heading."""
# Independent offline audit; Rust authority: runtime-core/src/model_io.rs (fixed_point_inverse_response).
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
    data = json.loads((DIR / "wind-heading-inputs.json").read_bytes())
    trace = json.loads((DIR / "choreography-wind-c-components.json").read_bytes())
    score = (DIR / "choreography-snapshot.json").read_bytes()
    if hashlib.sha256(score).hexdigest() != data["reference_sha256"] or trace["reference_sha256"] != data["reference_sha256"] or trace["source_bands_sha256"] != data["bands_sha256"]:
        raise ValueError("score or studio band identity mismatch")
    signals = {entry["id"]: entry["values"] for entry in trace["signals"]}
    first, end, fps = data["first_frame"], data["end_frame_exclusive"], data["fps"]
    if len(data["smoothed_mid_high"]) != end-first or len(signals["cyan_re"]) != end-first:
        raise ValueError("wind feature coverage mismatch")
    near = active_near = 0
    maximum_active = 0.0
    for i, (mid, high) in enumerate(data["smoothed_mid_high"]):
        time = (first+i)/fps
        route = smooth(max(0.0, time-483.21)/(499.68-483.21))
        angle = .78+2.22*route+.24*(mid-high)
        multiplier = cmath.exp(1j*angle)
        shore = multiplier/2.0-multiplier*multiplier/4.0
        marked = 1.0-cmath.sqrt(1.0-4.0*shore)
        distance = abs(abs(marked)-1.0)
        amplitude = abs(complex(signals["cyan_re"][i], signals["cyan_im"][i]))
        if distance < 1e-12:
            near += 1
            if amplitude > 1e-12:
                active_near += 1
                maximum_active = max(maximum_active, amplitude)
    if near != end-first or active_near == 0:
        raise ValueError(f"unexpected conditioning result: {near}, {active_near}")
    print(f"wind heading: {near} near-unit frames, {active_near} with saved cyan motion; peak {maximum_active:.6g}")


if __name__ == "__main__":
    main()
