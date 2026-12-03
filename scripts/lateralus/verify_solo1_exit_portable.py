"""Verify Solo 1 source responses through the original Post 2 blend."""
# Independent offline audit; Rust authority: runtime-core/src/choreography_solo1.rs, runtime-core/src/choreography_solo1_gains.rs.
# Registered diagnostic scope: shared/architecture_mirrors.json.

import cmath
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
    data = json.loads((DIR / "solo1-exit-inputs.json").read_bytes())
    evidence = json.loads((DIR / "choreography-postchorus2-full-c-components.json").read_bytes())
    raw = (DIR / "choreography-snapshot.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != data["reference_sha256"] or data["bands_sha256"] != evidence["source_bands_sha256"]:
        raise ValueError("score or studio input mismatch")
    for name in ("base", "cyan", "magenta", "radial"):
        if data["historical_replay_sha256"][name] != evidence["historical_replay_sha256"][name]:
            raise ValueError(f"historical replay mismatch: {name}")
    first, end, fps = data["first_frame"], data["end_frame_exclusive"], data["fps"]
    if len(data["samples"]) != end-first:
        raise ValueError("source coverage mismatch")
    multiplier = 1-cmath.sqrt(1-4*complex(-.745, .113))
    rate = -2/(multiplier*(1-multiplier))
    cyan = rate.conjugate()/abs(rate)
    phase = 2*math.pi*(271.71-1e-7-247.93)/(4*3*.705881)
    radial = cmath.exp(1j*phase)
    errors = {name: 0.0 for name in ("cyan", "magenta", "radial")}
    for i, sample in enumerate(data["samples"]):
        weight = 1.0-smooth(((first+i)/fps-271.71)/.7)
        expected = {"cyan": cyan*(.0014*sample["low"])*weight, "magenta": 1j*cyan*(.005*sample["high"])*weight, "radial": radial*(.004*sample["low"])*weight}
        for name, value in expected.items():
            errors[name] = max(errors[name], abs(value-complex(*sample["deltas"][name])))
    if max(errors.values()) > 1e-12:
        raise ValueError(f"Solo 1 handoff mismatch: {errors}")
    print(f"Solo 1 exit: {end-first} frames, component errors {errors}")


if __name__ == "__main__":
    main()
