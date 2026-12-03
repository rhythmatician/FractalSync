"""Reproduce the saved Swing seed journey and log-zoom interpolation."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import BPoly


def main() -> None:
    seed_source = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    zoom_source = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    target = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
    if seed_source["fps"] != target["fps"] or zoom_source["fps"] != target["fps"]:
        raise ValueError("different frame clocks")
    seed = np.array(seed_source["frames"], dtype=np.float64)
    zoom = np.array(zoom_source["frames"], dtype=np.float64)
    expected = np.array(target["frames"], dtype=np.float64)
    if seed.shape != expected.shape or zoom.shape != expected.shape:
        raise ValueError("different score dimensions")
    fps = target["fps"]
    t = np.arange(len(seed)) / fps
    i = np.flatnonzero((t >= 371) & (t < 377))
    u = (t[i] - 371) / 6
    w = u**3 * (10 - 15*u + 6*u*u)
    start, end = seed[round(371*fps), :2].copy(), seed[round(377*fps), :2].copy()
    seed[i, :2] = start + (end - start) * w[:, None]
    lo, hi = 371.2, 376.0
    l, r = round(lo*fps), round(hi*fps)
    q = np.log(zoom[:, 4])
    inds = np.arange(r-4, r+5)
    coef = np.polynomial.polynomial.polyfit((inds-r)/fps, q[inds], 3)
    curve = BPoly.from_derivatives([lo, hi], [[q[l], 0., 0.], [q[r], coef[1], 2*coef[2]]])
    j = np.flatnonzero((t >= lo) & (t < hi))
    zoom[j, 4] = np.exp(curve(t[j]))
    seed_error = np.max(np.abs(seed[i, :2] - expected[i, :2]), axis=0)
    zoom_error = float(np.max(np.abs(zoom[j, 4] - expected[j, 4])))
    print(json.dumps({"seed_frames": len(i), "seed_error": seed_error.tolist(),
                      "zoom_frames": len(j), "zoom_error": zoom_error,
                      "seed_start": start.tolist(), "seed_end": end.tolist()}))
    if max(*seed_error, zoom_error) > 1e-12:
        raise ValueError("historical operation does not reproduce the reference")


if __name__ == "__main__":
    main()
