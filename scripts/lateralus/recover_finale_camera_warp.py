"""Recover and verify the original finale zoom/rotation clock warp."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def main() -> None:
    zoom_path, rotation_path, score_path, output_path = map(Path, sys.argv[1:5])
    zoom_bytes, rotation_bytes, score_bytes = (p.read_bytes() for p in (zoom_path, rotation_path, score_path))
    zoom, rotation, score = map(json.loads, (zoom_bytes, rotation_bytes, score_bytes))
    fps = score["fps"]
    if zoom["fps"] != fps or rotation["fps"] != fps:
        raise ValueError("frame rates differ")
    z, r, approved = (np.asarray(x["frames"], dtype=float) for x in (zoom, rotation, score))
    if z.shape != approved.shape or r.shape != approved.shape:
        raise ValueError("frame counts differ")
    t = np.arange(len(approved))/fps
    def ease(x):
        x = np.clip(x, 0, 1)
        return x**4*(35-84*x+70*x*x-20*x**3)
    shift = .75*ease((t-437.5)/.75)*(1-ease((t-439.)/1.))
    idx = np.flatnonzero((t >= 437.5) & (t <= 440.))
    expected_zoom = np.interp(t[idx]+shift[idx], t, z[:,4])
    expected_rotation = np.interp(t[idx]+shift[idx], t, r[:,9])
    errors = [float(np.max(np.abs(expected_zoom-approved[idx,4]))),
              float(np.max(np.abs(expected_rotation-approved[idx,9])))]
    if max(errors) > 1e-12:
        raise ValueError(f"camera warp differs from approved: {errors}")
    # Include interpolation samples from the full reachable shifted clock,
    # including one neighbor on each side for endpoint interpolation.
    first = max(0, int(np.floor(np.min((t[idx]+shift[idx])*fps)))-1)
    end = min(len(t), int(np.ceil(np.max((t[idx]+shift[idx])*fps)))+2)
    out = {"version":1,"reference_sha256":hashlib.sha256(score_bytes).hexdigest(),
           "zoom_source_sha256":hashlib.sha256(zoom_bytes).hexdigest(),
           "rotation_source_sha256":hashlib.sha256(rotation_bytes).hexdigest(),
           "fps":fps,"start_seconds":437.5,"end_seconds":440.,"interval":"inclusive",
           "clock_warp":{"amount_seconds":.75,"attack_start":437.5,"attack_seconds":.75,
                         "release_start":439.,"release_seconds":1.,"shape":"septic_smoothstep"},
           "source_first_frame":first,"source_zoom":z[first:end,4].tolist(),
           "source_rotation":r[first:end,9].tolist(),
           "verification":{"frames":len(idx),"max_zoom_error":errors[0],"max_rotation_error":errors[1]},
           "provenance":"Session JSONL commands 42112 and 42274; interpolation of recorded camera channels, not an independent spline."}
    output_path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(out["verification"]))


if __name__ == "__main__":
    main()
