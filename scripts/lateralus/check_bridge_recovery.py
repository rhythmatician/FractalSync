"""Verify the recovered CycleBank bridge zoom against a recorded score.

The recovery artifact contains the selected, recorded phase trace and pre-edit
zoom. It is evidence from one studio performance, not a live CycleBank input.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path


def smooth7(value: float) -> float:
    x = min(1.0, max(0.0, value))
    return x**4 * (35.0 + x * (-84.0 + x * (70.0 - 20.0 * x)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score", type=Path)
    parser.add_argument("recovery", type=Path)
    args = parser.parse_args()
    raw = args.score.read_bytes()
    score = json.loads(raw)
    recovery = json.loads(args.recovery.read_text(encoding="utf-8"))
    if recovery["version"] != 1 or score["fps"] != recovery["fps"]:
        raise ValueError("unsupported recovery version or score frame rate")
    start = recovery["first_frame"]
    stop = recovery["end_frame_exclusive"]
    base = recovery["pre_edit_zoom"]
    phases = recovery["phase_at_frame"]
    if stop > len(score["frames"]) or len(base) != stop - start or len(phases) != stop - start:
        raise ValueError("recovery arrays do not match the score interval")
    max_error = 0.0
    for index in range(start, stop):
        time = index / recovery["fps"]
        phase = phases[index - start]
        breath = 0.5 + 0.5 * math.cos(phase)
        old_phase = 2.0 * math.pi * (time - 289.0) / recovery["eighth_seconds"] / recovery["old_breath_period_eighths"]
        old = 0.5 + 0.5 * math.cos(old_phase)
        window = smooth7((time - 289.0) / recovery["entry_fade_seconds"])
        expected = base[index - start] + recovery["zoom_adjustment_gain"] * (breath - old) * window
        actual = score["frames"][index][4]
        max_error = max(max_error, abs(expected - actual))
    print(f"Verified {stop-start} bridge zoom frames; maximum error: {max_error:.3g}")
    if hashlib.sha256(raw).hexdigest() != recovery["reference_sha256"]:
        print("Score hash differs from original reference; the checked passage may still match.")
    if max_error > 1e-12:
        raise SystemExit("The bridge zoom no longer matches this recovery artifact")


if __name__ == "__main__":
    main()
