"""Verify the saved held-vocal seed/camera interpolation against the score."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import BPoly


def main() -> None:
    before = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    after = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    if before["fps"] != after["fps"]:
        raise ValueError("different frame clocks")
    a = np.array(before["frames"], dtype=np.float64)
    expected = np.array(after["frames"], dtype=np.float64)
    if a.shape != expected.shape:
        raise ValueError("different score dimensions")
    fps = before["fps"]
    t = np.arange(len(a)) / fps
    start, end = 399.2, 400.95
    k = round(end * fps)
    inds = np.arange(k - 5, k + 1)
    z = a[inds, 0] + 1j * a[inds, 1]
    coef = np.polynomial.polynomial.polyfit((inds - k) / fps, z, 3)
    initial = complex(*a[round(399 * fps), :2])
    curve = BPoly.from_derivatives([start, end], [[initial, 0j, 0j], [z[-1], coef[1], 2 * coef[2]]])
    i = np.flatnonzero((t >= 399) & (t < end))
    new = np.full(len(i), initial, dtype=complex)
    mask = t[i] >= start
    new[mask] = curve(t[i[mask]])
    old = a[i, 0] + 1j * a[i, 1]
    root = lambda c: -0.5 * (1 + np.sqrt(-3 - 4 * c))
    shift = root(new) - root(old)
    a[i, 0], a[i, 1] = new.real, new.imag
    a[i, 2] += shift.real
    a[i, 3] += shift.imag
    errors = np.max(np.abs(a[i, :4] - expected[i, :4]), axis=0)
    print(json.dumps({"start": float(t[i[0]]), "end_exclusive": end,
                      "frames": len(i), "max_abs_errors_c_and_center": errors.tolist(),
                      "endpoint_velocity": [float(coef[1].real), float(coef[1].imag)],
                      "endpoint_acceleration": [float((2 * coef[2]).real), float((2 * coef[2]).imag)]}))
    if np.max(errors) > 1e-12:
        raise ValueError("historical operation does not reproduce the reference")


if __name__ == "__main__":
    main()
