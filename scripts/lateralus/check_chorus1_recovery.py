"""Verify the recovered Chorus 1 seed formula against the approved score.

The source signal must be the original 60 Hz low/mid/high bands; this is an
artifact check, not a renderer or playback implementation.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("score", type=Path)
    parser.add_argument("bands", type=Path)
    args = parser.parse_args()
    score = json.loads(args.score.read_text(encoding="utf-8"))
    frames = np.asarray(score["frames"], dtype=np.float64)
    bands = np.loadtxt(args.bands, dtype=np.float64)
    if bands.ndim != 2 or bands.shape[0] != len(frames) or bands.shape[1] < 3:
        raise ValueError("RMS bands do not match the recorded score")
    fps = score["fps"]
    t = np.arange(len(frames)) / fps
    body = np.zeros(len(frames))
    treble = np.zeros(len(frames))
    for i in range(1, len(frames)):
        body[i] = body[i - 1] + 0.1 * (bands[i, 0] - body[i - 1])
        treble[i] = treble[i - 1] + 0.1 * (bands[i, 2] - treble[i - 1])
    indices = np.flatnonzero((t >= 156.0) & (t < 166.2))
    age = t[indices] - 155.84
    u = np.clip(age / 0.8, 0.0, 1.0)
    window = u**4 * (35 + u * (-84 + u * (70 - 20 * u)))
    expected = complex(-0.6942364732799464, 0.3690863564258329) + 0.00016 * (
        0.44 * np.exp(0.58j * age) + 0.42 * (body[indices] - 0.48)
        + 0.32j * (treble[indices] - 0.34)
    ) * window
    actual = frames[indices, 0] + 1j * frames[indices, 1]
    error = float(np.max(np.abs(actual - expected)))
    print(f"Verified {len(indices)} samples; maximum complex error: {error:.3g}")
    if error > 1e-12:
        raise SystemExit("The reference or audio bands do not match this recovered formula")


if __name__ == "__main__":
    main()
