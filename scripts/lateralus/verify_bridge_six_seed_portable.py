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


def main() -> None:
    data = json.loads((DIR / "choreography-bridge-c-components.json").read_bytes())
    score = (DIR / "choreography-snapshot.json").read_bytes()
    if hashlib.sha256(score).hexdigest() != data["reference_sha256"]:
        raise ValueError("reference score identity mismatch")
    signals = {item["id"]: item["values"] for item in data["signals"]}
    fps = data["sample_rate_hz"]
    source_first = round(data["start_seconds"]*fps)
    first, end = 290*fps, math.ceil(336.65*fps)
    if len(signals["pulse_re"]) < end-source_first:
        raise ValueError("pulse coverage mismatch")
    error = 0.0
    for frame in range(first, end):
        time = frame/fps
        cue = max(cue for cue in (289.0, 297.0, 305.0, 322.0) if cue <= time)
        mix = smooth((time-cue)/.7)
        expected = pulse(time)*mix+pulse(cue-1e-7)*(1.0-mix)
        error = max(error, abs(expected-signals["pulse_re"][frame-source_first]))
    if error > 1e-12:
        raise ValueError(f"bridge six pulse mismatch: {error}")
    print(f"bridge six seed pulse: {end-first} frames, max error {error:.3g}")


if __name__ == "__main__":
    main()
