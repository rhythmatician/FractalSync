"""Check original retimed entry and outgoing Post 1 low-band weighting."""
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def smooth(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x*x*x*(10.0+x*(-15.0+6.0*x))


def smooth7(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x**4*(35.0+x*(-84.0+x*(70.0-20.0*x)))


def main() -> None:
    entry = json.loads((DIR / "choreography-postchorus1-handoff-c-components.json").read_bytes())
    exit_data = json.loads((DIR / "post1-exit-inputs.json").read_bytes())
    score_bytes = (DIR / "choreography-snapshot.json").read_bytes()
    if hashlib.sha256(score_bytes).hexdigest() != entry["reference_sha256"] or exit_data["reference_sha256"] != entry["reference_sha256"]:
        raise ValueError("reference score identity mismatch")
    for name in ("default", "base"):
        if exit_data["historical_replay_sha256"][name] != entry["historical_replay_sha256"][name]:
            raise ValueError(f"diagnostic identity mismatch: {name}")
    if exit_data["bands_sha256"] != entry["source_bands_sha256"]:
        raise ValueError("studio bands identity mismatch")
    signals = {signal["id"]: signal["values"] for signal in entry["signals"]}
    first = round(entry["start_seconds"]*entry["sample_rate_hz"])
    clock_error = max(abs(shift+smooth7(((first+i)/60.0-166.2)/4.6)) for i, shift in enumerate(signals["source_clock_shift"]))
    angle = .8*(178.68-1e-7-168.97)
    direction = complex(math.cos(angle), math.sin(angle))
    exit_error = 0.0
    for i, row in enumerate(exit_data["samples"]):
        time = (exit_data["first_frame"]+i)/exit_data["fps"]
        predicted = .09*row["low"]*(1.0-smooth((time-178.68)/.7))*direction
        exit_error = max(exit_error, abs(predicted-complex(*row["delta"])))
    if max(clock_error, exit_error) > 1e-12:
        raise ValueError(f"handoff verification failed: {clock_error}, {exit_error}")
    print(f"Post 1 entry {len(signals['source_clock_shift'])} frames clock error {clock_error:.3g}; exit {len(exit_data['samples'])} frames gain error {exit_error:.3g}")


if __name__ == "__main__":
    main()
