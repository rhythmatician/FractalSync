"""Verify original bridge real-axis anchor and source-time handoffs."""
import hashlib
import json
from pathlib import Path

from verify_bridge_six_seed_portable import smooth, smooth7


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def anchor(time: float) -> float:
    age = max(0.0, time-289.0)
    route_age = age*41.0/50.0 if age < 50.0 else 41.0+(age-50.0)*42.0/33.0
    route = -1.95+1.07*smooth(route_age/83.0)
    kick_age = time-20327.0/60.0
    alignment = smooth7((time-338.0+1.35)/1.35)*(1.0-smooth7((kick_age-.34)/.75))
    return route*(1.0-alignment)-1.425922026*alignment


def source(time: float) -> float:
    if time < 290.0:
        return anchor(290.0)
    if time >= 371.0:
        return anchor(371.0)*(1.0-smooth((time-371.0)/6.0))
    kick_cue = 20327.0/60.0
    cue = max(cue for cue in (289.0, 297.0, 305.0, 322.0, kick_cue) if cue <= time)
    mix = 1.0 if cue == kick_cue else smooth((time-cue)/.7)
    current = anchor(time)*mix+anchor(cue-1e-7)*(1.0-mix)
    fade = smooth((time-370.5)/.5)
    return current*(1.0-fade)+anchor(371.0)*fade


def main() -> None:
    data = json.loads((DIR / "choreography-bridge-c-components.json").read_bytes())
    score = (DIR / "choreography-snapshot.json").read_bytes()
    if hashlib.sha256(score).hexdigest() != data["reference_sha256"]:
        raise ValueError("reference score identity mismatch")
    signals = {item["id"]: item["values"] for item in data["signals"]}
    first, end, fps = round(data["start_seconds"]*60), round(data["end_seconds"]*60), data["sample_rate_hz"]
    if fps != 60 or len(signals["anchor_re"]) != end-first or len(signals["held_anchor_re"]) != end-first:
        raise ValueError("anchor coverage mismatch")
    error = max(abs(source(frame/fps)-signals["anchor_re"][frame-first]-signals["held_anchor_re"][frame-first]) for frame in range(first, end))
    if error > 1e-12:
        raise ValueError(f"anchor mismatch: {error}")
    print(f"bridge real-axis anchor: {end-first} frames, max error {error:.3g}")


if __name__ == "__main__":
    main()
