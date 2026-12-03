"""Verify coupled Chorus 2 cyan, additive cymbal and outgoing radial hold."""
# Independent offline audit; Rust authority: runtime-core/src/choreography_chorus2_radial.rs.
# Registered diagnostic scope: shared/architecture_mirrors.json.

import cmath
import hashlib
import json
import math
from pathlib import Path

from verify_chorus2_radial_portable import radial_delta, smooth


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def cyan(time: float, low: float, low_smoothed: float) -> complex:
    age = time-231.02
    multiplier = cmath.exp(1j*(2.81+.14*math.sin(age*.22)))
    outward = (multiplier-multiplier*multiplier)/2
    shore = multiplier/2-multiplier*multiplier/4+outward/abs(outward)*(.105*(low_smoothed-.60)+.012*math.sin(age*1.55))
    discriminant = 1-4*shore
    if discriminant.imag == 0.0 and discriminant.real <= 0.0:
        return 0j
    multiplier = 1-cmath.sqrt(discriminant)
    if abs(multiplier) <= 1.0:
        return 0j
    rate = -2/(multiplier*(1-multiplier))
    heading = rate.conjugate()/abs(rate)
    return heading*(.034*(low-.55))*smooth(age/.7)*(1-smooth((age-.47)/.33))


def exit_radial(time: float, frozen_low: float) -> complex:
    age = 247.93-1e-7-231.02
    angle = 2.82+.105*math.sin(age*.22)+.012*math.sin(age*1.55)
    direction = cmath.exp(1j*angle)
    base = 1.034*direction
    extra = .012*max(0.0, min(1.0, frozen_low/1.5))*direction
    return (extra/2-((base+extra)**2-base**2)/4)*(1-smooth((time-247.93)/.7))


def main() -> None:
    data = json.loads((DIR / "chorus2-composite-inputs.json").read_bytes())
    evidence = json.loads((DIR / "choreography-chorus2-c-components.json").read_bytes())
    raw = (DIR / "choreography-snapshot.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != data["reference_sha256"] or data["bands_sha256"] != evidence["source_bands_sha256"]:
        raise ValueError("score or band identity mismatch")
    for name in ("base", "radial", "cymbal", "default"):
        if data["historical_replay_sha256"][name] != evidence["historical_replay_sha256"][name]:
            raise ValueError(f"replay identity mismatch: {name}")
    frames = json.loads(raw)["frames"]
    first, split, end, fps = (data[k] for k in ("first_frame", "exit_first_frame", "end_frame_exclusive", "fps"))
    samples = data["samples"]
    if len(samples) != end-first:
        raise ValueError("diagnostic coverage mismatch")
    composite_error = score_error = exit_error = 0.0
    frozen_low = samples[split-first]["low_smoothed"]
    for i, row in enumerate(samples):
        frame = first+i
        base, radial, cymbal, original = (complex(*row[name]) for name in ("base", "radial", "cymbal", "default"))
        if frame < split:
            combined = base+radial_delta(frame/fps, row["low_smoothed"])+cyan(frame/fps, row["low"], row["low_smoothed"])+(cymbal-base)
            composite_error = max(composite_error, abs(combined-original))
            score_error = max(score_error, abs(original-complex(*frames[frame][:2])))
        else:
            exit_error = max(exit_error, abs(exit_radial(frame/fps, frozen_low)-(radial-base)))
    if max(composite_error, score_error, exit_error) > 1e-12:
        raise ValueError(f"Chorus 2 mismatch: composite={composite_error}, score={score_error}, exit={exit_error}")
    print(f"Chorus 2 composite {split-first} frames error {composite_error:.3g}, score {score_error:.3g}; exit {end-split} frames error {exit_error:.3g}")


if __name__ == "__main__":
    main()
