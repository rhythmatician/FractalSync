"""Verify and extract the historical solo-2 pit-stop seed decomposition.

Arguments: pre-reactive score, five-band studio features, approved score,
output JSON. This reproduces the saved session script; it is offline evidence
because scipy's Gaussian filters use future samples.
"""
# Historical recovery oracle; Rust authority: runtime-core/src/model_io.rs (fixed_point_effect_headings), runtime-core/src/choreography_pitstop_gains.rs.
# Executable parity and its limits: backend/tests/test_lateralus_recovery_parity.py.

import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d


def scale_heading(route: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """Historical NumPy oracle on the regular repelling fixed-point chart."""
    lam = 1-np.sqrt(1-4*route)
    rate = -2/(lam*(1-lam))
    return np.conjugate(rate)/np.abs(rate)


def main() -> None:
    before_path, bands_path, approved_path, output_path = map(Path, sys.argv[1:5])
    original = json.loads(before_path.read_text(encoding="utf-8"))
    approved_bytes = approved_path.read_bytes()
    approved = json.loads(approved_bytes)
    fps = original["fps"]
    if fps != approved["fps"]:
        raise ValueError("score clocks differ")
    old = np.asarray(original["frames"], dtype=float)
    target = np.asarray(approved["frames"], dtype=float)
    bands = np.loadtxt(bands_path)
    if old.shape != target.shape or len(bands) != len(old):
        raise ValueError("inputs have different frame counts")

    def smooth(x):
        v = np.clip(x, 0, 1)
        return v**4 * (35 - 84*v + 70*v*v - 20*v**3)

    def shore(theta, gap):
        z = np.exp(1j*theta)
        tangent = .5j*(z-z*z)
        return z/2-z*z/4 + gap*(-1j*tangent/np.abs(tangent))

    def inside(z):
        x, y = z.real, z.imag
        q = (x-.25)**2+y*y
        return q*(q+x-.25) <= y*y/4

    start, first, leave1, second, leave2, end = 432., 434.72, 436.03, 436.70, 437.68, 439.
    idx = np.arange(round(start*fps), round(end*fps)+1)
    t = idx/fps
    base = old[idx, 0] + 1j*old[idx, 1]
    dest = complex(*old[round(end*fps), :2])
    grid = np.linspace(.2, math.pi-.001, 30000)
    candidate = shore(grid, .018)
    theta0 = grid[np.argmin(abs(candidate-base[0]))]
    th1, th2 = 3*math.pi/4, 2*math.pi/5
    th3 = grid[np.argmin(abs(candidate-dest))]
    theta = theta0 + (th1-theta0)*smooth((t-start)/(first-start)) + (th2-th1)*smooth((t-leave1)/(second-leave1)) + (th3-th2)*smooth((t-leave2)/(end-leave2))
    gap = .018 + (.025-.018)*smooth((t-start)/(first-start)) + (.055-.025)*smooth((t-leave1)/(second-leave1)) + (.018-.055)*smooth((t-leave2)/(end-leave2))
    route = shore(theta, gap)
    route = base + (route-base)*smooth((t-start)/1.)
    route += (dest-route)*smooth((t-(end-.45))/.45)
    if np.any(inside(route)):
        raise ValueError("authored path enters cardioid")
    scale = scale_heading(route)
    turn = 1j*scale
    low = gaussian_filter1d(bands[:, 0], 1.2)
    high = gaussian_filter1d(bands[:, 2], 1.2)
    low -= gaussian_filter1d(low, 18)
    high -= gaussian_filter1d(high, 18)
    envelope = smooth((t-start)/.6)*(1-smooth((t-(end-.18))/.18))
    cyan_scalar = .030*low[idx]*envelope
    magenta_scalar = .022*high[idx]*envelope
    cyan = cyan_scalar*scale
    magenta = magenta_scalar*turn
    requested = cyan+magenta
    factor = np.ones(len(idx))
    for _ in range(18):
        factor[inside(route+factor*requested)] *= .5
    final = route+factor*requested
    error = np.max(np.abs(np.column_stack([final.real, final.imag])-target[idx, :2]))
    if error > 1e-12 or np.any(inside(final)):
        raise ValueError(f"replay differs from approved seed (max error {error})")
    correction = (factor-1)*requested

    def pair(z):
        return [float(z.real), float(z.imag)]

    frames = [{"authored": pair(a), "cyan_request": pair(c), "magenta_request": pair(m),
               "cyan_scalar": float(cs), "magenta_scalar": float(ms),
               "cyan_basis": pair(cb), "magenta_basis": pair(mb),
               "constraint_correction": pair(x), "final": pair(z)}
              for a, c, m, x, z, cs, ms, cb, mb in zip(route, cyan, magenta, correction, final,
                  cyan_scalar, magenta_scalar, scale, turn)]
    out = {"version": 1, "reference_sha256": hashlib.sha256(approved_bytes).hexdigest(),
           "bands_sha256": hashlib.sha256(bands_path.read_bytes()).hexdigest(),
           "before_sha256": hashlib.sha256(before_path.read_bytes()).hexdigest(),
           "fps": fps, "first_frame": int(idx[0]), "source": "recorded_studio_gaussian_noncausal",
           "scalar_units": "signed displacement in the c plane before cardioid limiting",
           "max_error": float(error), "clipped_frames": int(np.count_nonzero(factor < 1)), "frames": frames}
    output_path.write_text(json.dumps(out, separators=(",", ":"))+"\n", encoding="utf-8")
    print(json.dumps({key: out[key] for key in ("first_frame", "max_error", "clipped_frames")}))


if __name__ == "__main__":
    main()
