"""Verify and extract the generated fixed-clock finale sawtooth components."""
import hashlib
import json
import math
from pathlib import Path
import sys


def main() -> None:
    finale_path, score_path, output_path = map(Path, sys.argv[1:4])
    finale = json.loads(finale_path.read_text(encoding="utf-8"))["finale"]
    score_bytes = score_path.read_bytes()
    score = json.loads(score_bytes)
    fps = score["fps"]
    samples = finale["frames"]
    if len(samples) != 721:
        raise ValueError("unexpected finale sample count")
    anchors = [sample["anchor"] for sample in samples]
    seeds = [sample["seed"] for sample in samples]
    def scalar(sample):
        phase = sample["phase"]
        reset = finale["reset_fraction"]
        span = 1. - reset
        if phase < span:
            wave = 1. - phase/span
        else:
            u = (phase-span)/reset
            smooth = u*u*u*(10.+u*(-15.+6.*u))
            wave = smooth - reset/span*(u-smooth)
        return finale["chart_excursion"]*(wave-.5+finale["bias"])
    scalars = [scalar(sample) for sample in samples]
    drift = [seeds[-1][k] - seeds[0][k] for k in range(2)]
    first, end = math.ceil(443*fps), math.ceil(483.21*fps)
    frames = []
    max_error = 0.
    for i in range(first, end):
        t = i/fps
        age = t-439.
        position = (((age/finale["cycle_seconds"]+.575)/3.) % 1.)*720.
        j = min(int(position), 719)
        frac = position-j
        anchor = [anchors[j][k]+(anchors[j+1][k]-anchors[j][k])*frac for k in range(2)]
        seed = [seeds[j][k]+(seeds[j+1][k]-seeds[j][k])*frac for k in range(2)]
        authored = [anchor[k]-drift[k]*position/720. + drift[k]*min(max(age/49.71,0.),1.) for k in range(2)]
        cyan = [seed[k]-anchor[k] for k in range(2)]
        final = [authored[k]+cyan[k] for k in range(2)]
        max_error = max(max_error, *(abs(final[k]-score["frames"][i][k]) for k in range(2)))
        cyan_scalar = scalars[j]+(scalars[j+1]-scalars[j])*frac
        frames.append({"authored": authored, "cyan_request": cyan, "magenta_request": [0.,0.],
                       "cyan_scalar": cyan_scalar, "magenta_scalar": 0.,
                       "constraint_correction": [0.,0.], "final": final})
    if max_error > 1e-12:
        raise ValueError(f"finale replay differs from approved score: {max_error}")
    out = {"version":1,"reference_sha256":hashlib.sha256(score_bytes).hexdigest(),
           "finale_sha256":hashlib.sha256(finale_path.read_bytes()).hexdigest(),
           "fps":fps,"first_frame":first,"source":"studio_fixed_clock_sawtooth",
           "scalar_units":"signed c-plane displacement at source samples, linearly interpolated; vector basis also changes between samples",
           "max_error":max_error,"frames":frames}
    output_path.write_text(json.dumps(out,separators=(",", ":"))+"\n",encoding="utf-8")
    print(json.dumps({"first_frame":first,"frames":len(frames),"max_error":max_error}))


if __name__ == "__main__":
    main()
