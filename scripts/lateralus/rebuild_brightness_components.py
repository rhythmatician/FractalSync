"""Reconstruct studio brightness evidence from score, bands and lane metadata.

Usage: python rebuild_brightness_components.py SCORE BANDS TEMPLATES OUTPUT_DIR

TEMPLATES is the directory containing the checked-in component artifacts; only
their lane names, descriptions and clocks are used, never their saved samples.
This is offline evidence recovery, not a live Player feature.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

if len(sys.argv) != 5:
    raise SystemExit(__doc__)
score_path, bands_path, template_dir, output_dir = map(Path, sys.argv[1:])
score = json.loads(score_path.read_text(encoding="utf-8"))
bands = [[float(x) for x in line.split()] for line in bands_path.read_text().splitlines()]
fps = score["fps"]
if fps != 60 or len(bands) != len(score["frames"]) or any(len(row) < 3 for row in bands):
    raise SystemExit("Expected the original 60 Hz score and three-band RMS")
if any(not math.isfinite(value) for row in bands for value in row[:3]):
    raise SystemExit("Bands contain nonfinite values")
if any(len(frame) < 8 or not math.isfinite(frame[7]) for frame in score["frames"]):
    raise SystemExit("Score contains invalid brightness values")
score_hash = hashlib.sha256(score_path.read_bytes()).hexdigest()
bands_hash = hashlib.sha256(bands_path.read_bytes()).hexdigest()

def smooth(value: float) -> float:
    x = max(0.0, min(1.0, value))
    return x**3 * (10 - 15*x + 6*x*x)

def ease(value: float) -> float:
    x = max(0.0, min(1.0, value))
    return x**4 * (35 + x * (-84 + x * (70 - 20*x)))

slow, low16, high16, attack = [], [0.0] * len(bands), [0.0] * len(bands), []
state = body = pulse = 0.0
for i, row in enumerate(bands):
    state += .018 * (row[0] - state)
    slow.append(state)
    body += .09 * (row[0] - body)
    pulse = max(max(0.0, min(1.0, (row[0] - body - .09) / .62)), .84 * pulse)
    attack.append(pulse)
    if i:
        low16[i] = low16[i-1] + .16 * (row[0] - low16[i-1])
        high16[i] = high16[i-1] + .16 * (row[2] - high16[i-1])

crash = next(i for i in range(73 * fps, 75 * fps)
             if bands[i][2] > .38 and bands[i][0] > .48 and bands[i][2] - bands[i-3][2] > .12)
swell_first = round((crash / fps - .62) * fps)
swell_progress, accumulated = [], 0.0
for row in bands[swell_first:crash]:
    accumulated += .05 + row[1]**2
    swell_progress.append(accumulated)

def eighth(time: float, origin: float) -> float:
    return (.5 + .5 * math.cos(math.tau * (time - origin) / .328)) ** 5

def old_chorus_terms(index: int) -> tuple[float, float]:
    weight = smooth((index / fps - 168.97) / .7)
    return .2 * bands[index][0] * weight, .18 * bands[index][2] * (1 - weight)

def sample_terms(time: float) -> tuple[float, float]:
    sample = time - ease((time - 166.2) / 4.6) if time < 170.8 else time
    clock = sample * fps
    left = math.floor(clock)
    fraction = clock - left
    a, b = old_chorus_terms(left), old_chorus_terms(left + 1)
    return tuple(a[i] * (1 - fraction) + b[i] * fraction for i in range(2))

before_bridge = score["frames"][round(289 * fps) - 1][7]
spiral_target = score["frames"][round(372 * fps)][7]
phase = (372 - 1e-7 - 289) / (.705881 * .5)
frozen_hats = (.5 + .5 * math.cos(math.tau * phase / 5))**6
human_initial = .64 + .3 * ease(.8 / 3.75)

def values(name: str, i: int) -> list[float]:
    t = i / fps
    low, _mid, high = bands[i][:3]
    if name == "intro":
        base, opening = .55, .16 * (1 - smooth(t / 30))
        weight = smooth(swell_progress[i-swell_first] / swell_progress[-1]) if i >= swell_first else 0.0
        return [base, opening, (.65 + .18*high - base - opening)*weight]
    if name == "instrumental-chorus":
        return [.65, .18 * high]
    if name in {"verse1", "verse2"}:
        start = 98.85 if name == "verse1" else 178.68
        base, low_term, beat = .55, .09*slow[i], .18*eighth(t, start)
        previous = .65 + (.18*high if name == "verse1" else .20*low)
        return [base, low_term, beat, (1-smooth((t-start)/.7))*(previous-base-low_term-beat)]
    if name in {"prechorus1", "prechorus2"}:
        start, origin = (124.04, 98.85) if name == "prechorus1" else (203.55, 178.68)
        earlier = start - 1e-7
        previous = .55 + .09*slow[round(earlier*fps)] + .18*eighth(earlier, origin)
        low_term = .09*slow[i]
        return [.55, low_term, (1-smooth((t-start)/.7))*(previous-.55-low_term)]
    if name in {"leadin1", "leadin2"}:
        return [.55, .09*slow[i], 0.0]
    if name == "chorus1":
        low_term = 0.0
        high_term = .18*high
        prior = .55 + .09*slow[round((152.66-1e-7)*fps)]
        transition = (1-smooth((t-152.66)/.7))*(prior-.65-high_term)
        if t >= 166.2:
            low_term, high_term = sample_terms(t)
            transition = 0.0
        return [.65, low_term, high_term, transition]
    if name == "postchorus1":
        low_term, high_term = sample_terms(t)
        return [.65, low_term, high_term]
    if name == "chorus2":
        prior = .55 + .09*slow[round((231.02-1e-7)*fps)]
        high_term = .18*high
        return [.65, high_term, (1-smooth((t-231.02)/.7))*(prior-.65-high_term)]
    if name == "solo1":
        return [.64, 0.0, (1-smooth((t-247.93)/.7))*(.65+.18*high-.64)]
    if name == "postchorus2":
        base, raw = .65, .2*low
        transition = (1-smooth((t-271.71)/.7))*(.64-base-raw)
        w0 = ease((t-273)/1.35)*(1-ease((t-285.8)/3.2))
        w1 = ease(t-285)
        weight = w0 + (1-w0)*w1
        return [base, raw, transition, weight*(.56-base-raw-transition),
                weight*.12*max(0.0,min(1.5,low16[i])), weight*.23*max(0.0,min(1.5,high16[i]))]
    if name.startswith("bridge-"):
        base = .396
        entry = (before_bridge-.396)*(1-ease((t-289)/.5))
        exit_term = (.64-.396)*ease((t-371.5)/.5)
        build = (spiral_target-base-entry-exit_term)*smooth((t-289)/83)*smooth((t-289)/.5)
        return [base, entry, exit_term, build]
    if name in {"swing", "human-held", "human-fill"}:
        previous = (.44+.15*frozen_hats+.14*low)*.9
        transition = (previous-.64)*(1-smooth((t-372)/1.1))
        pre = .3*ease((t-397.2)/3.75) if 397.2 <= t < 398 else 0.0
        peak = 0.0
        if 398 <= t < 403.1:
            r = 1-(1-max(0.0,min(1.0,(t-398)/2)))**2
            fall = ease((t-402.35)/.75)
            peak = (human_initial+(1-human_initial)*r)*(1-fall)+.64*fall-.64
        return [.64, transition, pre, peak]
    if name in {"solo2", "pinch-harmonics"}:
        return [.64]
    if name == "finale-spiral":
        return [.64, (1-smooth((t-499.68)/1.1))*(.79+.1*low-.64)]
    if name.startswith("finale-"):
        base, low_term = .79, .1*low
        kick = .08*attack[i]*smooth((t-439)/.45)*(1-smooth(t-(483.21-1)))
        return [base, low_term, kick, (1-smooth((t-439)/.7))*(.64-base-low_term-kick)]
    if name == "held-chords":
        attenuation = 1 - .55*smooth((t-557)/7.1)
        base, low_term = .48*attenuation, .31*low*attenuation
        transition = (1-smooth((t-531)/.7))*(.64-base-low_term)
        return [base, low_term, transition]
    raise ValueError(f"Unknown scene: {name}")

output_dir.mkdir(parents=True, exist_ok=True)
files = sorted(template_dir.glob("choreography-*-brightness-components.json"))
if not files:
    raise SystemExit("No component metadata templates found")
for path in files:
    artifact = json.loads(path.read_text(encoding="utf-8"))
    if artifact["reference_sha256"] != score_hash or artifact["bands_sha256"] != bands_hash:
        raise SystemExit(f"Template does not match score/bands: {path}")
    name = path.name.removeprefix("choreography-").removesuffix("-brightness-components.json")
    first = round(artifact["start_seconds"] * fps)
    count = len(artifact["components"][0]["values"])
    lanes = [[] for _ in artifact["components"]]
    for i in range(first, first + count):
        frame = values(name, i)
        if (len(frame) != len(lanes) or not all(math.isfinite(value) for value in frame)
                or abs(sum(frame) - score["frames"][i][7]) > 2e-12):
            raise SystemExit(f"Recovered components differ at frame {i}: {name}")
        for lane, value in zip(lanes, frame):
            lane.append(value)
    for component, lane in zip(artifact["components"], lanes):
        component["values"] = lane
    (output_dir / path.name).write_text(json.dumps(artifact, separators=(",", ":")) + "\n", encoding="utf-8")
print(f"Rebuilt {len(files)} brightness artifacts from score and bands")
