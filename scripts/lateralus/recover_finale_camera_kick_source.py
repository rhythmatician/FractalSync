"""Capture the original studio kick state for finale camera replay.

Usage: python recover_finale_camera_kick_source.py BANDS OUTPUT
The private band file is read but not included in the output.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "docs/research/lateralus/finale-camera-drives.json"
EXPECTED_BANDS = "7a5b3a9c8fd6bbb297d824ef3782f237aa195b028fbd15c02b6f4da80e204884"

def smooth(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x*x*x*(10.0+x*(-15.0+6.0*x))

def main() -> None:
    bands_path, output_path = map(Path, sys.argv[1:3])
    raw = bands_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED_BANDS:
        raise ValueError("studio bands do not match the original source")
    ref = json.loads(REFERENCE.read_bytes())
    body = pulse = 0.0
    samples = []
    first, end = 437*60+30, 484*60
    for i, line in enumerate(raw.splitlines()):
        low = float(line.split()[0])
        body += (low-body)*0.09
        hit = max(0.0, min(1.0, (low-body-0.09)/0.62))
        pulse = max(hit, 0.84*pulse)
        if first <= i < end:
            t = i/60.0
            gain = smooth((t-439.0)/0.45)*(1.0-smooth(t-482.21))
            samples.append(pulse*gain)
    if len(samples) != end-first:
        raise ValueError("band sample coverage is insufficient")
    weights = [1,8,28,56,70,56,28,8,1]
    offsets = [-44,-33,-22,-11,0,11,22,33,44]
    error = 0.0
    for j, expected in enumerate(ref["kick_multiplier"]):
        i = ref["first_frame"]+j
        t = i/60.0
        local = i-first
        center = math.log1p(0.32*samples[local])
        if t >= 449.97:
            filtered = sum(w*math.log1p(0.32*samples[local+offset]) for w,offset in zip(weights,offsets))/256.0
            center += (filtered-center)*0.65*smooth((t-449.97)/1.5)
        error = max(error, abs(math.exp(center)-expected))
    if error > 1e-12:
        raise ValueError(f"kick multiplier mismatch: {error}")
    output = {"version":1,"fps":60,"reference_sha256":ref["reference_sha256"],"bands_sha256":EXPECTED_BANDS,
              "first_frame":first,"end_frame_exclusive":end,"kick_input":samples,
              "verification":{"multiplier_max_error":error},
              "limitations":"Recorded studio attack; symmetric smoothing uses future inputs. Camera rotation and the earlier clock warp remain coupled dependencies."}
    output_path.write_text(json.dumps(output,separators=(",", ":"))+"\n",encoding="utf-8")
    print(f"Recovered {len(samples)} source frames; smoothed multiplier max error {error:.3g}")

if __name__ == "__main__":
    main()
