"""Verify the complete saved studio brightness decomposition.

Usage: python check_all_brightness_components.py SCORE.json BANDS.txt ARTIFACT_DIR
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

if len(sys.argv) != 4:
    raise SystemExit(__doc__)
score_path, bands_path, artifact_dir = map(Path, sys.argv[1:])
score = json.loads(score_path.read_text(encoding="utf-8"))
score_hash = hashlib.sha256(score_path.read_bytes()).hexdigest()
bands_hash = hashlib.sha256(bands_path.read_bytes()).hexdigest()
fps = score["fps"]
coverage = [0] * len(score["frames"])
maximum = 0.0
paths = sorted(artifact_dir.glob("choreography-*-brightness-components.json"))
if not paths:
    raise SystemExit("No brightness artifacts found")
for path in paths:
    artifact = json.loads(path.read_text(encoding="utf-8"))
    if (artifact["reference_sha256"] != score_hash or artifact["bands_sha256"] != bands_hash
            or artifact["sample_rate_hz"] != fps):
        raise SystemExit(f"Mismatched evidence: {path}")
    first = round(artifact["start_seconds"] * fps)
    components = artifact["components"]
    if not components:
        raise SystemExit(f"Empty components: {path}")
    length = len(components[0]["values"])
    if not length or any(len(c["values"]) != length for c in components):
        raise SystemExit(f"Mismatched component lengths: {path}")
    if first < 0 or first + length > len(coverage):
        raise SystemExit(f"Component clock outside score: {path}")
    for i in range(length):
        values = [component["values"][i] for component in components]
        if not all(math.isfinite(value) for value in values):
            raise SystemExit(f"Nonfinite component: {path}")
        coverage[first + i] += 1
        maximum = max(maximum, abs(sum(values) - score["frames"][first + i][7]))
if any(value != 1 for value in coverage):
    raise SystemExit("Brightness coverage has gaps or overlaps")
if maximum > 2e-12:
    raise SystemExit(f"Brightness reconstruction error exceeds tolerance: {maximum}")
print(f"{len(paths)} artifacts cover {len(coverage)} frames exactly once; max error {maximum:.3g}")
