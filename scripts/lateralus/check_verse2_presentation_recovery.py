"""Verify recovered Verse 2 brightness and hue against the approved score.

Usage: python check_verse2_presentation_recovery.py SCORE.json STUDIO_BANDS.txt
This checks numeric score channels; the browser's verse palette filter is a
separate, later presentation stage documented in the accompanying evidence.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

if len(sys.argv) not in (3, 4):
    raise SystemExit(__doc__)
score = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
bands = [[float(x) for x in line.split()] for line in Path(sys.argv[2]).read_text().splitlines()]
frames = score["frames"]
fps = score["fps"]
if fps != 60 or len(bands) != len(frames) or any(len(row) < 3 for row in bands):
    raise SystemExit("Bands and score must share the original 60 Hz clock")

smoothed: list[tuple[float, float]] = []
low_state = mid_state = 0.0
for low, mid, *_ in bands:
    low_state += (low - low_state) * .018
    mid_state += (mid - mid_state) * .018
    smoothed.append((low_state, mid_state))

start = 178.68
end = 203.55
transition = .7
previous_hue = (.05 + .18 * (start - 1e-7 - 168.97)
                + .30 * smoothed[round(start * fps)][1]) % 1
max_brightness = max_hue = 0.0
direct_mismatches = checked = 0
for i, frame in enumerate(frames):
    t = i / fps
    if not start <= t < end:
        continue
    checked += 1
    low, _mid = smoothed[i]
    eighth = (.5 + .5 * math.cos(math.tau * (t - start) / .328)) ** 5
    body = .55 + .09 * low + .18 * eighth
    raw_previous = .65 + .20 * bands[i][0]
    u = max(0.0, min(1.0, (t - start) / transition))
    mix = u * u * u * (10 + u * (-15 + 6 * u))
    brightness = raw_previous + (body - raw_previous) * mix
    body_hue = .58 + .15 * smoothed[i][1]
    hue = previous_hue + (body_hue - previous_hue) * mix + 5
    max_brightness = max(max_brightness, abs(frame[7] - brightness))
    max_hue = max(max_hue, abs(frame[5] - hue))
    direct_mismatches += abs(frame[7] - body) > 1e-12

print(f"Verse 2: {checked} frames; direct brightness mismatches: {direct_mismatches}")
print(f"With .7-second transition: max brightness error {max_brightness:.3g}; hue {max_hue:.3g}")
if checked != 1492 or direct_mismatches != 42 or max_brightness > 2e-12 or max_hue > 2e-12:
    raise SystemExit("Presentation reconstruction mismatch")
if len(sys.argv) == 4:
    saved = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
    if (saved["reference_sha256"] != hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()
            or saved["bands_sha256"] != hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest()
            or saved["sample_rate_hz"] != fps):
        raise SystemExit("Contribution artifact does not match the score and bands")
    first = round(saved["start_seconds"] * fps)
    components = saved["components"]
    if not components or any(len(c["values"]) != checked for c in components):
        raise SystemExit("Contribution artifact has an invalid component length")
    error = max(abs(sum(c["values"][i] for c in components) - frames[first+i][7])
                for i in range(checked))
    print(f"Saved contributions: {len(components)} lanes, max sum error {error:.3g}")
    if error > 2e-12:
        raise SystemExit("Contribution lanes do not sum to recorded brightness")
