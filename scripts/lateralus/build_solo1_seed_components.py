"""Build the verified studio Guitar solo 1 seed decomposition.

Usage: python build_solo1_seed_components.py SCORE BANDS3 BANDS5 BASE CYAN MAGENTA RADIAL ORIGINAL OUTPUT

The four diagnostic replays use the same original audio and geometric inputs.
They are inspection intermediates and must not be used as rehearsal scores.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

if len(sys.argv) != 10:
    raise SystemExit(__doc__)
score_path, bands3_path, bands5_path, base_path, cyan_path, magenta_path, radial_path, original_path, output_path = map(Path, sys.argv[1:])

def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

score = json.loads(score_path.read_text(encoding="utf-8"))
replays = {key: json.loads(path.read_text(encoding="utf-8")) for key, path in (
    ("base", base_path), ("cyan", cyan_path), ("magenta", magenta_path),
    ("radial", radial_path), ("original", original_path))}
bands3 = [[float(x) for x in line.split()] for line in bands3_path.read_text().splitlines()]
bands5 = [[float(x) for x in line.split()] for line in bands5_path.read_text().splitlines()]
fps, count = score["fps"], len(score["frames"])
if (fps != 60 or len(bands3) != count or len(bands5) != count
        or any(len(a) != 3 or len(b) != 5 or a != b[:3] for a, b in zip(bands3, bands5))
        or any(replay["fps"] != fps or len(replay["frames"]) != count for replay in replays.values())):
    raise SystemExit("Score, replay clocks and historical feature inputs do not match")
if any(not math.isfinite(x) for row in bands5 for x in row):
    raise SystemExit("Feature input contains nonfinite values")
indices = [i for i in range(count) if 247.93 <= i / fps < 271.71]
metadata = {
    "seed_base_re": ("Baseline Re(c)", "Authored anchor/orbit and incoming chorus motion, with solo audio terms removed.", "complex c"),
    "seed_base_im": ("Baseline Im(c)", "Authored anchor/orbit and incoming chorus motion, with solo audio terms removed.", "complex c"),
    "cyan_re": ("Cyan contribution Re(c)", "Low-band cyan seed offset after scene blending.", "complex c"),
    "cyan_im": ("Cyan contribution Im(c)", "Low-band cyan seed offset after scene blending.", "complex c"),
    "magenta_re": ("Magenta contribution Re(c)", "High-band magenta seed offset after scene blending.", "complex c"),
    "magenta_im": ("Magenta contribution Im(c)", "High-band magenta seed offset after scene blending.", "complex c"),
    "radial_re": ("Orbit radius contribution Re(c)", "Low-band orbit-radius motion after scene blending; distinct from cyan.", "complex c"),
    "radial_im": ("Orbit radius contribution Im(c)", "Low-band orbit-radius motion after scene blending; distinct from cyan.", "complex c"),
    "cyan_request": ("Cyan request", "0.0014 × low-band RMS before the solo entrance blend.", "complex c amplitude"),
    "magenta_request": ("Magenta request", "0.005 × high-band RMS before the solo entrance blend.", "complex c amplitude"),
    "radial_request": ("Orbit radius request", "0.004 × low-band RMS before the solo entrance blend.", "complex c amplitude"),
    "scene_transition_weight": ("Scene transition weight", "Smooth 0.7-second incoming solo blend.", "dimensionless"),
}
signals: dict[str, list[float]] = {key: [] for key in metadata}
maximum = 0.0
for key, replay in replays.items():
    if key == "original":
        continue
    for i, (frame, original) in enumerate(zip(replay["frames"], replays["original"]["frames"])):
        if len(frame) != 10 or len(original) != 10 or any(not math.isfinite(x) for x in frame + original):
            raise SystemExit("Replay contains invalid values")
        if not (247.93 <= i / fps < 271.71) and frame != original:
            raise SystemExit(f"Replay {key} changed an unrelated scene")
for i in indices:
    base, cyan, magenta, radial, original = (replays[key]["frames"][i] for key in ("base", "cyan", "magenta", "radial", "original"))
    for j, axis in enumerate(("re", "im")):
        authored, c_cyan, c_magenta, c_radial = base[j], cyan[j]-base[j], magenta[j]-base[j], radial[j]-base[j]
        for key, value in (("seed_base_"+axis, authored), ("cyan_"+axis, c_cyan),
                           ("magenta_"+axis, c_magenta), ("radial_"+axis, c_radial)):
            signals[key].append(value)
        maximum = max(maximum, abs(authored+c_cyan+c_magenta+c_radial-score["frames"][i][j]),
                      abs(original[j]-score["frames"][i][j]))
    signals["cyan_request"].append(.0014*bands5[i][0])
    signals["magenta_request"].append(.005*bands5[i][2])
    signals["radial_request"].append(.004*bands5[i][0])
    u=max(0., min(1., (i/fps-247.93)/.7))
    signals["scene_transition_weight"].append(u**3*(10-15*u+6*u*u))
if len(indices) != 1427 or maximum > 2e-12:
    raise SystemExit(f"Guitar solo 1 replay does not match approved score: {maximum}")
artifact = {"reference_sha256":digest(score_path),"bands_sha256":digest(bands3_path),
            "source_bands_sha256":digest(bands5_path),"sample_rate_hz":fps,
            "start_seconds":indices[0]/fps,"end_seconds":271.71,"max_reference_error":maximum,
            "signals":[{"id":key,"label":metadata[key][0],"source":metadata[key][1],
                        "units":metadata[key][2],"values":values} for key, values in signals.items()]}
output_path.write_text(json.dumps(artifact, separators=(",", ":"))+"\n", encoding="utf-8")
print(f"{len(indices)} Guitar solo 1 frames; max approved seed error {maximum:.3g}")
