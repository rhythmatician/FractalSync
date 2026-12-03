"""Verify filtered kick-thump seed response through bridge handoffs."""
import hashlib
import json
from pathlib import Path

from verify_bridge_six_seed_portable import smooth, smooth7


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def thump(time: float, attack: float, gain: float = .365) -> float:
    age = time-20327.0/60.0
    alignment = smooth7((time-338.0+1.35)/1.35)*(1.0-smooth7((age-.34)/.75))
    excess = max(0.0, attack-.12)
    armed = smooth7((age+.22)/.17)
    return min(gain*excess*smooth(excess/.035), .074)*armed*alignment


def main() -> None:
    data = json.loads((DIR / "bridge-thump-inputs.json").read_bytes())
    trace = json.loads((DIR / "choreography-bridge-c-components.json").read_bytes())
    score = (DIR / "choreography-snapshot.json").read_bytes()
    if hashlib.sha256(score).hexdigest() != data["reference_sha256"] or trace["reference_sha256"] != data["reference_sha256"] or trace["source_bands_sha256"] != data["bands_sha256"]:
        raise ValueError("score or studio band identity mismatch")
    signals = {entry["id"]: entry["values"] for entry in trace["signals"]}
    first, end, fps = data["first_frame"], data["end_frame_exclusive"], data["fps"]
    if len(data["bridge_attack"]) != end-first or len(signals["thump_re"]) != end-first:
        raise ValueError("attack coverage mismatch")
    error = changed = 0.0
    for i, attack in enumerate(data["bridge_attack"]):
        time = (first+i)/fps
        weight = (1.0-smooth((time-370.5)/.5)) if time >= 290.0 else 0.0
        predicted = thump(time, attack)*weight
        actual = signals["thump_re"][i]+signals["held_thump_re"][i]
        error = max(error, abs(predicted-actual))
        changed = max(changed, abs(predicted-thump(time, attack, 0.0)*weight))
    if error > 1e-12 or changed <= 1e-8:
        raise ValueError(f"thump verification failed: {error}, {changed}")
    print(f"bridge thump: {end-first} frames, max error {error:.3g}; gain affects output")


if __name__ == "__main__":
    main()
