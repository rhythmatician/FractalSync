"""Build the verified studio Verse 2 seed decomposition from Rust replays.

Usage: python build_verse2_seed_components.py SCORE BANDS3 BANDS5 BASE CYAN MAGENTA LIMITED OUTPUT

BASE, CYAN and MAGENTA are offline generator modes using the same combined
direction and lobe extent; LIMITED is the original generator output. Every
mode must use the identical feature and geometric inputs. See
verse2-seed-components.md for reproducible commands and limitations.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math
import sys
from pathlib import Path

if len(sys.argv) != 9:
    raise SystemExit(__doc__)
score_path, bands3_path, bands5_path, base_path, cyan_path, magenta_path, limited_path, output_path = map(Path, sys.argv[1:])

def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

score = read(score_path)
replays = {key: read(path) for key, path in (("base", base_path), ("cyan", cyan_path),
                                              ("magenta", magenta_path), ("limited", limited_path))}
bands3 = [[float(x) for x in line.split()] for line in bands3_path.read_text().splitlines()]
bands5 = [[float(x) for x in line.split()] for line in bands5_path.read_text().splitlines()]
fps = score["fps"]
count = len(score["frames"])
if (fps != 60 or len(bands3) != count or len(bands5) != count
        or any(len(a) != 3 or len(b) != 5 or a != b[:3] for a, b in zip(bands3, bands5))
        or any(replay["fps"] != fps or len(replay["frames"]) != count for replay in replays.values())):
    raise SystemExit("Score, replay clocks and historical feature inputs do not match")
if any(not math.isfinite(x) for row in bands5 for x in row):
    raise SystemExit("Feature input contains nonfinite values")
if any(len(frame) != 10 or not all(math.isfinite(value) for value in frame[:2]) for frame in score["frames"]):
    raise SystemExit("Reference contains invalid seed values")
for key in ("base", "cyan", "magenta"):
    for i, (frame, limited) in enumerate(zip(replays[key]["frames"], replays["limited"]["frames"])):
        if len(frame) != 10 or len(limited) != 10:
            raise SystemExit("Replay contains an invalid frame")
        in_verse = 178.68 <= i / fps < 203.55
        if any(not math.isfinite(value) for value in frame + limited):
            raise SystemExit("Replay contains nonfinite values")
        if frame[2:] != limited[2:] or (not in_verse and frame[:2] != limited[:2]):
            raise SystemExit(f"Replay {key} changed an unrelated scene or channel")

# The historical generator shadows its frame index with this global lyric-row
# index before reading hi_hat_attack[index]. Reproduce that recorded behavior;
# do not silently repair playback in an evidence builder.
annotation_root = Path(__file__).resolve().parents[2] / "docs/research/lateralus/annotations"
phrases_path = annotation_root / "studio-rehearsal-phrases.json"
overrides_path = annotation_root / "studio-vocal-onsets.json"
phrases = read(phrases_path)
overrides = read(overrides_path)
onsets = []
for phrase in phrases:
    if phrase.get("track") != "studio" or phrase.get("syllables") not in (1, 2, 3, 5, 8, 13):
        continue
    onset = phrase["start_seconds"]
    if phrase["syllables"] == 3 and 100.7 < onset < 101.4:
        onset = 101.0
    elif phrase["syllables"] == 3 and 180.1 < onset < 180.7:
        onset = 180.37
    onset = next((corrected for original, corrected in overrides if abs(original-onset) < .001), onset)
    onsets.append(onset)
onsets.sort()

hat_body = hat_pulse = 0.0
attacks = []
for row in bands5:
    hat_body += .09 * (row[3] - hat_body)
    candidate = max(0.0, min(1.0, (row[3] - hat_body - .035) / .24))
    hat_pulse = max(candidate, hat_pulse * .77)
    attacks.append(hat_pulse)

metadata = {
    "seed_base_re": ("Baseline Re(c)", "Authored and incoming scene motion with Verse 2 lobe response removed, after original spatial blends.", "complex c"),
    "seed_base_im": ("Baseline Im(c)", "Authored and incoming scene motion with Verse 2 lobe response removed, after original spatial blends.", "complex c"),
    "cyan_re": ("Cyan contribution Re(c)", "Unlimited cyan response using the actual combined direction and lobe extent, after spatial blends and conjugation.", "complex c"),
    "cyan_im": ("Cyan contribution Im(c)", "Unlimited cyan response using the actual combined direction and lobe extent, after spatial blends and conjugation.", "complex c"),
    "magenta_re": ("Magenta contribution Re(c)", "Unlimited magenta response using the actual combined direction and lobe extent, after spatial blends and conjugation.", "complex c"),
    "magenta_im": ("Magenta contribution Im(c)", "Unlimited magenta response using the actual combined direction and lobe extent, after spatial blends and conjugation.", "complex c"),
    "limiter_re": ("Lobe limiter correction Re(c)", "Signed difference from combined unlimited response to the actual bounded lobe result, after spatial blends.", "complex c"),
    "limiter_im": ("Lobe limiter correction Im(c)", "Signed difference from combined unlimited response to the actual bounded lobe result, after spatial blends.", "complex c"),
    "cyan_request": ("Cyan request", "Dimensionless clamp(low RMS / 0.92), before lobe and spatial transition weighting.", "dimensionless"),
    "magenta_request": ("Magenta request", "Historical clamp(0.38 high RMS + 1.12 hi-hat attack at lyric-row index); the indexed attack is not sampled at the current audio frame.", "dimensionless"),
    "scene_transition_weight": ("Scene transition weight", "Smooth 0.7-second incoming verse blend; geodesic/rest-specific weights are already included in the Cartesian traces.", "dimensionless"),
}
signals: dict[str, list[float]] = {key: [] for key in metadata}
indices = [i for i in range(count) if 178.68 <= i / fps < 203.55]
maximum = 0.0
for i in indices:
    base, cyan, magenta, limited = (replays[key]["frames"][i] for key in ("base", "cyan", "magenta", "limited"))
    for j, axis in enumerate(("re", "im")):
        authored = base[j]
        c_cyan = cyan[j] - authored
        c_magenta = magenta[j] - authored
        limiter = limited[j] - (authored + c_cyan + c_magenta)
        for key, value in (("seed_base_" + axis, authored), ("cyan_" + axis, c_cyan),
                           ("magenta_" + axis, c_magenta), ("limiter_" + axis, limiter)):
            if not math.isfinite(value):
                raise SystemExit("Replay produced nonfinite contribution")
            signals[key].append(value)
        maximum = max(maximum, abs(authored+c_cyan+c_magenta+limiter-score["frames"][i][j]))
    signals["cyan_request"].append(max(0.0, min(1.0, bands5[i][0] / .92)))
    signals["magenta_request"].append(max(0.0, min(1.0, .38*bands5[i][2] + 1.12*attacks[bisect.bisect_right(onsets, i/fps)])))
    u = max(0.0, min(1.0, (i/fps - 178.68) / .7))
    signals["scene_transition_weight"].append(u**3 * (10-15*u+6*u*u))
if len(indices) != 1492 or maximum > 2e-12:
    raise SystemExit(f"Verse 2 replay does not match approved score: {maximum}")
artifact = {
    "reference_sha256": file_hash(score_path), "bands_sha256": file_hash(bands3_path),
    "source_bands_sha256": file_hash(bands5_path), "phrases_sha256": file_hash(phrases_path),
    "onset_overrides_sha256": file_hash(overrides_path), "sample_rate_hz": fps,
    "start_seconds": indices[0] / fps, "end_seconds": 203.55,
    "max_reference_error": maximum,
    "signals": [{"id": key, "label": metadata[key][0], "source": metadata[key][1],
                 "units": metadata[key][2], "values": values} for key, values in signals.items()],
}
output_path.write_text(json.dumps(artifact, separators=(",", ":")) + "\n", encoding="utf-8")
print(f"{len(indices)} Verse 2 frames; maximum approved seed error {maximum:.3g}")
