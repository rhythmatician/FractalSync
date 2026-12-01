"""Verify the original timed six-eighth bridge seed pulse and joins."""
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def smooth(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x*x*x*(10.0+x*(-15.0+6.0*x))


def pulse(time: float, amplitude: float = .004) -> float:
    phase = (time-289.0)/(.705881*.5)
    return amplitude*(.5+.5*math.cos(2.0*math.pi*phase/6.0))**6


def smooth7(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x**4*(35.0+x*(-84.0+x*(70.0-20.0*x)))


def aligned_pulse(time: float) -> float:
    kick_age = time-20327.0/60.0
    alignment = smooth7((time-338.0+1.35)/1.35)*(1.0-smooth7((kick_age-.34)/.75))
    return pulse(time)*(1.0-alignment)


def main() -> None:
    data = json.loads((DIR / "choreography-bridge-c-components.json").read_bytes())
    score = (DIR / "choreography-snapshot.json").read_bytes()
    if hashlib.sha256(score).hexdigest() != data["reference_sha256"]:
        raise ValueError("reference score identity mismatch")
    signals = {item["id"]: item["values"] for item in data["signals"]}
    fps = data["sample_rate_hz"]
    source_first = round(data["start_seconds"]*fps)
    first, end = 289*fps, 377*fps
    if len(signals["pulse_re"]) < end-source_first or len(signals["held_pulse_re"]) < end-source_first:
        raise ValueError("pulse coverage mismatch")
    error = 0.0
    for frame in range(first, end):
        time = frame/fps
        if time < 290.0:
            expected = aligned_pulse(290.0)
        elif time < 371.0:
            kick_cue = 20327.0/60.0
            cue = max(cue for cue in (289.0, 297.0, 305.0, 322.0, kick_cue) if cue <= time)
            mix = 1.0 if cue == kick_cue else smooth((time-cue)/.7)
            current = aligned_pulse(time)*mix+aligned_pulse(cue-1e-7)*(1.0-mix)
            fade = smooth((time-370.5)/.5)
            expected = current*(1.0-fade)+aligned_pulse(371.0)*fade
        else:
            expected = aligned_pulse(371.0)*(1.0-smooth((time-371.0)/6.0))
        actual = signals["pulse_re"][frame-source_first]+signals["held_pulse_re"][frame-source_first]
        error = max(error, abs(expected-actual))
    if error > 1e-12:
        raise ValueError(f"bridge six pulse mismatch: {error}")
    print(f"bridge six seed pulse: {end-first} frames, max error {error:.3g}")


if __name__ == "__main__":
    main()
