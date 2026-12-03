"""Check whether the historical chorus mid-band hue survives in the studio score."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
score_path = ROOT / "docs/research/lateralus/choreography-snapshot.json"
bands_path = ROOT.parent / "FractalSync/tmp/live-setlist/lateralus-full-bands.txt"
assert hashlib.sha256(score_path.read_bytes()).hexdigest() == "adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565"
assert hashlib.sha256(bands_path.read_bytes()).hexdigest() == "25671e10faee6c6372ed8f46e95fc80035f829254d7e515995aba4560996271a"
score = json.loads(score_path.read_text(encoding="utf-8"))
bands = [[float(x) for x in line.split()] for line in bands_path.read_text().splitlines()]
windows = [(73.76666666666667, 98.85), (152.66, 169.97), (231.02, 247.93)]

def s7(x: float) -> float:
    u = max(0.0, min(1.0, x))
    return u**4 * (35 - 84*u + 70*u*u - 20*u**3)

for lo, hi in [(74.5, 98.0), (154., 165.), (232., 247.)]:
    errors = []
    offsets = []
    for i in range(round(lo*60), round(hi*60)):
        t = i / 60
        phase = sum(2.5*s7((t-start)/(end-start)) for start,end in windows)
        remainder = score["frames"][i][5] - phase - (0.02 + 0.13*bands[i][1])
        assert score["frames"][i][8] == 0, (lo, hi, i)
        offsets.append(remainder)
        errors.append(abs(remainder - round(remainder)))
    assert max(errors) < 5e-14, (lo, hi, max(errors))
    print(f"{lo}–{hi}: max modulo-one residual {max(errors):.9g}, offset range {min(offsets):.6g}–{max(offsets):.6g}")

before_phase_path = ROOT.parent / "FractalSync/tmp/live-setlist/lateralus-before-chorus-gradient-phase.json"
before_tail_path = ROOT.parent / "FractalSync/tmp/live-setlist/lateralus-chorus1-moving-mini-80.json"
assert hashlib.sha256(before_phase_path.read_bytes()).hexdigest() == "bc650babbfabcfd7b62230bf7bd8fa7236fcdeb401ea339ded8b39a782843d9e"
assert hashlib.sha256(before_tail_path.read_bytes()).hexdigest() == "5bd29b30fd25b303e53b749a13762b4c4dbad5f2328b31cdd1f573a770c38af2"
before_phase = json.loads(before_phase_path.read_text(encoding="utf-8"))["frames"]
before_tail = json.loads(before_tail_path.read_text(encoding="utf-8"))["frames"]
warp_error = 0.0
phase_error = 0.0
for i in range(round(166.2 * 60), round(170.8 * 60)):
    time = i / 60
    sampled = (time - s7((time - 166.2) / 4.6)) * 60
    left = int(sampled)
    fraction = sampled - left
    original = before_tail[left][5] * (1 - fraction) + before_tail[left + 1][5] * fraction
    warp_error = max(warp_error, abs(before_phase[i][5] - original))
    offset = sum(2.5*s7((time-start)/(end-start)) for start,end in windows)
    phase_error = max(phase_error, abs((score["frames"][i][5] - before_phase[i][5] - offset + .5) % 1 - .5))
print(f"Chorus 1 tail: retiming error {warp_error:.9g}; later phase-edit error {phase_error:.9g}")
assert warp_error < 1e-12 and phase_error < 1e-12

slow_mid = []
state = 0.0
for band in bands:
    state += (band[1] - state) * .018
    slow_mid.append(state)
for cue in (152.66, 231.02):
    cue_frame = round((cue - 1e-7) * 60)
    outgoing = .58 + .15 * slow_mid[cue_frame] + .27
    error = 0.0
    for i in range(int(cue * 60 + .999999), int((cue + .7) * 60)):
        time = i / 60
        u = max(0.0, min(1.0, (time - cue) / .7))
        weight = u**3*(10-15*u+6*u*u)
        incoming = .02 + .13 * bands[i][1]
        expected = outgoing + (incoming-outgoing)*weight
        offset = sum(2.5*s7((time-start)/(end-start)) for start,end in windows)
        error = max(error, abs((score["frames"][i][5] - expected - offset + .5) % 1 - .5))
    print(f"Chorus entry {cue}: maximum hue residual {error:.9g}")
    assert error < 1e-12

crash = next(i for i in range(73*60, 75*60) if bands[i][2] > .38 and bands[i][0] > .48 and bands[i][2] - bands[i-3][2] > .12)
swell_first = round((crash / 60 - .62) * 60)
increments = [.05 + bands[i][1]**2 for i in range(swell_first, crash)]
total = sum(increments)
accumulated = 0.0
error = 0.0
for i in range(swell_first, crash):
    accumulated += increments[i-swell_first]
    u = accumulated/total
    weight = u**3*(10-15*u+6*u*u)
    outgoing = .54 + .09*slow_mid[i]
    incoming = .02 + .13*bands[i][1]
    expected = outgoing + (incoming-outgoing)*weight
    error = max(error, abs((score["frames"][i][5]-expected+.5)%1-.5))
print(f"Instrumental swell: crash {crash/60:.6f}, maximum hue residual {error:.9g}")
assert error < 1e-12

error = 0.0
for i in range(531*60, int(531.7*60)):
    time=i/60
    u=(time-531)/.7
    weight=u**3*(10-15*u+6*u*u)
    outgoing=.58+.15*bands[i][1]
    incoming=.03+.18*bands[i][0]+.36*bands[i][1]
    expected=outgoing+(incoming-outgoing)*weight
    error=max(error,abs((score["frames"][i][5]-expected-18.5+.5)%1-.5))
print(f"Outro entry maximum hue residual {error:.9g}")
assert error < 1e-12
