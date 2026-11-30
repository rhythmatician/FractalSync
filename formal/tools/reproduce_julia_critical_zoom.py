#!/usr/bin/env python3
"""Render the #310 critical-centered Julia experiment, independently of runtime.

Optional research requirements: Python 3, numpy, Pillow. No runtime/training
modules or reference pixels are imported. From the repository root:

    python formal/tools/reproduce_julia_critical_zoom.py --output julia-deep.png
    python formal/tools/reproduce_julia_critical_zoom.py --diameter 3.2 --output julia-full.png
    python formal/tools/reproduce_julia_critical_zoom.py --kind mandelbrot --output mandelbrot.png

Defaults reproduce the example's settings: Julia, center 0, horizontal diameter
0.009860138819832269, 640x480 pixels, 3x3 RGB supersampling, radius 16, 10,000
iterations. Add --width 80 --height 60 --supersample 1 for a small smoke render.
The palette offset changes only colors of the same computed field.

The reference lower-panel Julia parameter is unspecified. This is a new,
explicit same-c Julia experiment, not a reconstruction of that lower panel.
The upper Mandelbrot option reconstructs geometry, not the exact 2009 palette.
RGB anchors come from the author's later public renderer; the interpolation,
phase, and scale here are illustrative:
https://github.com/josch/mandelbrot_zomb/blob/72e06177513e3eaa7dec91888e939888ff8a8a18/src/deepZoom/MandelAnimator.java
https://commons.wikimedia.org/wiki/File:Golden_traditional_Wiki_animation.gif

Binary64 boundary pixels can depend on operation order and platform math.
The committed PNG hash identifies an artifact, not a cross-platform guarantee.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from numpy.typing import NDArray
from PIL import Image

CX = -0.743643887037151
CY = 0.131825904205330
JULIA_DIAMETER = 0.009860138819832269
MANDELBROT_DIAMETER = 0.000000000051299
ESCAPE_RADIUS = 16.0
PALETTE = np.array([
    (14, 11, 82), (14, 60, 165), (78, 154, 220), (176, 229, 255),
    (249, 253, 239), (249, 229, 96), (249, 181, 15), (217, 108, 3),
    (134, 32, 13), (57, 4, 35), (14, 11, 82),
], dtype=np.float64)


def escape_samples(
    zr: NDArray[np.float64], zi: NDArray[np.float64],
    cr: NDArray[np.float64], ci: NDArray[np.float64],
    max_iterations: int,
) -> NDArray[np.float64]:
    """Smooth escape counts for equally shaped arrays of initial z and c.

    The cap is an unresolved sentinel, not evidence of set membership. As in
    the source experiment, samples that reach the cap retain that sentinel.
    """
    shape = zr.shape
    zr, zi = zr.ravel().copy(), zi.ravel().copy()
    cr, ci = cr.ravel().copy(), ci.ravel().copy()
    ids = np.arange(zr.size)
    mu = np.full(zr.size, float(max_iterations))
    for n in range(max_iterations):
        zr2, zi2 = zr * zr, zi * zi
        mag2 = zr2 + zi2
        escaped = mag2 >= ESCAPE_RADIUS**2
        if np.any(escaped):
            # n counts completed z <- z^2+c steps. The additive normalization
            # changes color phase, and cannot create separate background shapes.
            mu[ids[escaped]] = n + 1 - np.log2(np.log(np.sqrt(mag2[escaped])))
            keep = ~escaped
            ids, cr, ci = ids[keep], cr[keep], ci[keep]
            zr, zi, zr2, zi2 = zr[keep], zi[keep], zr2[keep], zi2[keep]
        if ids.size == 0:
            break
        zi = 2 * zr * zi + ci
        zr = zr2 - zi2 + cr
    return mu.reshape(shape)


def escape_field(
    width: int, height: int, max_iterations: int,
    kind: str = "julia", diameter: float | None = None,
) -> NDArray[np.float64]:
    """Julia varies z0 around zero; Mandelbrot varies c around (CX, CY)."""
    if diameter is None:
        diameter = MANDELBROT_DIAMETER if kind == "mandelbrot" else JULIA_DIAMETER
    real = diameter * ((np.arange(width) + 0.5) / width - 0.5)
    # Divide before multiplying, preserving the original C++ sample convention.
    imag = diameter * ((height / 2 - np.arange(height) - 0.5) / width)
    x = np.broadcast_to(real, (height, width)).copy()
    y = np.broadcast_to(imag[:, None], (height, width)).copy()
    if kind == "julia":
        return escape_samples(x, y, np.full_like(x, CX), np.full_like(y, CY), max_iterations)
    return escape_samples(np.zeros_like(x), np.zeros_like(y), x + CX, y + CY, max_iterations)


def colorize(
    mu: NDArray[np.float64], max_iterations: int, palette_offset: float,
) -> NDArray[np.float64]:
    phase = np.mod(np.sqrt(np.maximum(mu + palette_offset, 0.0)) / 32.0, 1.0)
    position = np.linspace(0.0, 1.0, len(PALETTE))
    rgb = np.stack([np.interp(phase, position, PALETTE[:, k]) for k in range(3)], axis=-1)
    rgb[mu >= max_iterations] = 0
    return rgb


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--supersample", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--kind", choices=["mandelbrot", "julia"], default="julia")
    parser.add_argument("--diameter", type=float,
                        help="Horizontal extent; defaults to the deep Julia or Mandelbrot crop.")
    parser.add_argument("--palette-offset", type=float,
                        help="Color-only smooth-count offset; default 1000 for Julia, 0 for Mandelbrot.")
    parser.add_argument("--output", type=Path, default=Path("julia-deep-background.png"))
    parser.add_argument("--save-field", type=Path)
    parser.add_argument("--metadata", type=Path, help="Write settings, counts, and image hashes as JSON.")
    args = parser.parse_args()
    if min(args.width, args.height, args.supersample, args.iterations) < 1:
        parser.error("Dimensions, supersampling, and iteration limit must be positive.")
    diameter = args.diameter
    if diameter is None:
        diameter = MANDELBROT_DIAMETER if args.kind == "mandelbrot" else JULIA_DIAMETER
    if not math.isfinite(diameter) or diameter <= 0:
        parser.error("Diameter must be finite and positive.")
    offset = args.palette_offset
    if offset is None:
        offset = 0.0 if args.kind == "mandelbrot" else 1000.0
    if not math.isfinite(offset):
        parser.error("Palette offset must be finite.")
    start = time.monotonic()
    s = args.supersample
    mu = escape_field(args.width * s, args.height * s, args.iterations, args.kind, diameter)
    rgb = colorize(mu, args.iterations, offset)
    # Average sample colors, not the escape-count values.
    rgb = rgb.reshape(args.height, s, args.width, s, 3).mean(axis=(1, 3))
    pixels = np.rint(np.clip(rgb, 0, 255)).astype(np.uint8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(args.output)
    if args.save_field:
        args.save_field.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.save_field, smooth_escape=mu)
    cap_count = int(np.count_nonzero(mu >= args.iterations))
    metadata = {
        "kind": args.kind,
        "c_or_parameter_center": ["-0.743643887037151", "0.131825904205330"],
        "arithmetic": "IEEE binary64, separate real and imaginary operations",
        "horizontal_diameter": diameter,
        "output_pixels": [args.width, args.height],
        "sample_pixels": [args.width * s, args.height * s],
        "supersample": s,
        "max_iterations": args.iterations,
        "escape_radius": ESCAPE_RADIUS,
        "palette_offset": offset,
        "smooth_escape_range": [float(mu.min()), float(mu.max())],
        "unresolved_at_cap": cap_count,
        "total_samples": int(mu.size),
        "png_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "rgb_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
    }
    if args.metadata:
        args.metadata.parent.mkdir(parents=True, exist_ok=True)
        args.metadata.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output} in {time.monotonic() - start:.1f} seconds")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
