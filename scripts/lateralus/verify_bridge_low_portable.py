"""Verify original bridge low-band seed response and held endpoints."""
import hashlib
import json
from pathlib import Path

from verify_bridge_six_seed_portable import smooth, smooth7


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def alignment(time: float) -> float:
    kick_age = time-20327.0/60.0
    return smooth7((time-338.0+1.35)/1.35)*(1.0-smooth7((kick_age-.34)/.75))


def main() -> None:
    data = json.loads((DIR / "bridge-low-inputs.json").read_bytes())
    trace = json.loads((DIR / "choreography-bridge-c-components.json").read_bytes())
    raw = (DIR / "choreography-snapshot.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != data["reference_sha256"] or trace["reference_sha256"] != data["reference_sha256"] or trace["source_bands_sha256"] != data["bands_sha256"]:
        raise ValueError("score or studio band identity mismatch")
    signals = {item["id"]: item["values"] for item in trace["signals"]}
    fps = data["fps"]
    first, source_end = data["first_frame"], data["end_frame_exclusive"]
    end = 377*fps
    low = data["low"]
    if len(low) != source_end-first or source_end != 371*fps+1 or len(signals["low_re"]) != end-first:
        raise ValueError("low-band source coverage mismatch")
    def value(time: float, current_low: float, gain: float) -> float:
        return gain*current_low*(1.0-alignment(time))
    entry = value(290.0, low[290*fps-first], .005)
    endpoint = value(371.0, low[371*fps-first], .045)
    error = 0.0
    for frame in range(first, end):
        time = frame/fps
        if time < 290.0:
            predicted = entry
        elif time < 371.0:
            kick = 20327.0/60.0
            cue = max(cue for cue in (289.0, 297.0, 305.0, 322.0, kick) if cue <= time)
            mix = 1.0 if cue == kick else smooth((time-cue)/.7)
            gain = .045 if cue == kick else .005
            current = value(time, low[frame-first], gain)*mix+value(cue-1e-7, low[frame-first], .005)*(1.0-mix)
            fade = smooth((time-370.5)/.5)
            predicted = current*(1.0-fade)+endpoint*fade
        else:
            predicted = endpoint*(1.0-smooth((time-371.0)/6.0))
        actual = signals["low_re"][frame-first]+signals["held_low_re"][frame-first]
        error = max(error, abs(predicted-actual))
    if error > 1e-12:
        raise ValueError(f"bridge low response mismatch: {error}")
    print(f"bridge low seed: {end-first} frames, max error {error:.3g}")


if __name__ == "__main__":
    main()
