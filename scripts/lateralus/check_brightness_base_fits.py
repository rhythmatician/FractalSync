"""Verify the authored brightness node fits against the recovered components.

Usage: python check_brightness_base_fits.py SCORE BANDS COMPONENT_DIR FITS
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math
import sys
from pathlib import Path

if len(sys.argv) != 5:
    raise SystemExit(__doc__)
score_path, band_path, component_dir, fit_path = map(Path, sys.argv[1:])
score = json.loads(score_path.read_text(encoding="utf-8"))
fit = json.loads(fit_path.read_text(encoding="utf-8"))
fps = score["fps"]
if (fit["reference_sha256"] != hashlib.sha256(score_path.read_bytes()).hexdigest()
        or fit["bands_sha256"] != hashlib.sha256(band_path.read_bytes()).hexdigest()):
    raise SystemExit("Fit does not match the reference score and bands")
scenes = {scene["start"]: scene for scene in fit["scenes"]}
if len(scenes) != len(score["cues"]):
    raise SystemExit("Fit must contain each cue exactly once")
cue_times = [cue[0] for cue in score["cues"]]
maximum = 0.0
checked = 0
for path in component_dir.glob("choreography-*-brightness-components.json"):
    artifact = json.loads(path.read_text(encoding="utf-8"))
    if (artifact["reference_sha256"] != fit["reference_sha256"]
            or artifact["bands_sha256"] != fit["bands_sha256"]
            or artifact["sample_rate_hz"] != fps):
        raise SystemExit(f"Mismatched component evidence: {path}")
    first = round(artifact["start_seconds"] * fps)
    scene_index = bisect.bisect_right(cue_times, artifact["start_seconds"] + 1e-10) - 1
    scene = scenes[cue_times[scene_index]]
    if (scene["name"] != score["cues"][scene_index][1]
            or scene["interpolation"] not in ("smooth", "quintic")
            or scene.get("reference_interpolation", scene["interpolation"]) != scene["interpolation"]):
        raise SystemExit("Scene mismatch")
    keys = scene["keyframes"]
    if keys != scene["reference_keyframes"] or not keys:
        raise SystemExit("Initial editable and reference nodes must match")
    times = [key["time"] for key in keys]
    if (any(not math.isfinite(key["time"]) or not math.isfinite(key["value"]) for key in keys)
            or any(a >= b for a, b in zip(times, times[1:]))
            or abs(times[0] - scene["start"]) > 1e-10
            or abs(times[-1] - scene["end"]) > 1e-10):
        raise SystemExit("Invalid or missing scene boundary nodes")
    components = {component["id"]: component["values"] for component in artifact["components"]}
    if any(key not in components for key in scene["components"]):
        raise SystemExit("Fitted component does not exist")
    count = len(next(iter(components.values())))
    max_scene_error = 0.0
    for i in range(count):
        time = (first + i) / fps
        right = bisect.bisect_left(times, time)
        if right == 0:
            value = keys[0]["value"]
        elif right == len(keys):
            value = keys[-1]["value"]
        else:
            a, b = keys[right-1], keys[right]
            u = max(0.0, min(1.0, (time - a["time"]) / (b["time"] - a["time"])))
            if scene["interpolation"] == "smooth":
                ease = u**4 * (35 + u*(-84 + u*(70 - 20*u)))
                value = a["value"] + (b["value"] - a["value"])*ease
            else:
                ease = u**3 * (10 + u*(-15 + 6*u))
                value = a["value"] + (b["value"] - a["value"])*ease
        original = sum(components[key][i] for key in scene["components"])
        max_scene_error = max(max_scene_error, abs(value - original))
    if max_scene_error > fit["tolerance"] + 1e-12:
        raise SystemExit(f"Brightness base fit exceeds tolerance: {scene['name']}")
    if abs(max_scene_error - scene["max_error"]) > 1e-10:
        raise SystemExit(f"Reported fit error is incorrect: {scene['name']}")
    for hold_start, hold_end in scene["holds"]:
        if not any(abs(t-hold_start)<1e-10 for t in times) or not any(abs(t-hold_end)<1e-10 for t in times):
            raise SystemExit(f"Hold endpoints not protected: {scene['name']}")
    maximum = max(maximum, max_scene_error)
    checked += count
if checked != len(score["frames"]):
    raise SystemExit("Component evidence does not cover the full score")
print(f"{len(scenes)} scene fits, {checked} samples; max base error {maximum:.6g}")
