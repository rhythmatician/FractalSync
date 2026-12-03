"""Check saved signed brightness lanes against their reference score.

Usage: python check_brightness_components.py SCORE.json BANDS.txt COMPONENTS.json
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

if len(sys.argv) != 4:
    raise SystemExit(__doc__)
score_path, band_path, component_path = map(Path, sys.argv[1:])
score = json.loads(score_path.read_text(encoding="utf-8"))
artifact = json.loads(component_path.read_text(encoding="utf-8"))
if (artifact["reference_sha256"] != hashlib.sha256(score_path.read_bytes()).hexdigest()
        or artifact["bands_sha256"] != hashlib.sha256(band_path.read_bytes()).hexdigest()
        or artifact["sample_rate_hz"] != score["fps"]):
    raise SystemExit("Component evidence does not match the score and bands")
first = round(artifact["start_seconds"] * score["fps"])
components = artifact["components"]
if not components:
    raise SystemExit("No components")
count = len(components[0]["values"])
if not count or any(len(c["values"]) != count for c in components):
    raise SystemExit("Component lengths do not match")
if first < 0 or first + count > len(score["frames"]):
    raise SystemExit("Components are outside the score")
error = 0.0
for i in range(count):
    values = [c["values"][i] for c in components]
    if not all(math.isfinite(v) for v in values):
        raise SystemExit("Nonfinite component")
    error = max(error, abs(sum(values) - score["frames"][first+i][7]))
print(f"{count} frames, {len(components)} components, max brightness error {error:.3g}")
if error > 2e-12:
    raise SystemExit("Components do not reproduce recorded brightness")
