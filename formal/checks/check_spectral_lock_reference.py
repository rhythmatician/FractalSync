"""Independent offline comparison of ideal spectral-lock reference paths (#339).

Not a runtime controller, metric-screened trajectory, or canonical renderer.
Requires numpy and pillow; run with --out DIR. The Rust example separately
checks the reference planner against the installed GeometryProvider.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, __version__ as pillow_version

RATIO = (2, 3)
START_SCALE = -0.10
END_SCALE = -0.615
START_TURN = math.pi
TARGET_TURN = (-math.tau * RATIO[0] / RATIO[1]) % math.tau
MODES = (("off", 0.0), ("partial_bias", 0.5), ("locked", 1.0))
FRAMES = 141
SCALES = np.linspace(START_SCALE, END_SCALE, 516)
SIZE = 192
CAP = 160


def parameter(s: np.ndarray | float, t: np.ndarray | float) -> np.ndarray:
    m = np.exp(-np.asarray(s) - 1j * np.asarray(t))
    c = m * (2 - m) / 4
    if not np.all((np.abs(m) > 1) & (m.real < 1) & (np.abs(c) < 2)):
        raise ValueError("invalid marked repelling chart or Map radius")
    return c


def classify(c: np.ndarray, burn: int = 8192) -> np.ndarray:
    """0 escaped; -1 unresolved; positive numerical least-period candidate."""
    z = np.zeros_like(c)
    escaped = np.zeros(c.shape, dtype=bool)
    tail = []
    for j in range(burn + 65):
        z[~escaped] = z[~escaped] ** 2 + c[~escaped]
        escaped |= np.abs(z) > 2
        if j >= burn:
            tail.append(z.copy())
    tail = np.array(tail)
    p = np.full(c.shape, -1, dtype=int)
    p[escaped] = 0
    pending = ~escaped
    for k in range(1, 33):
        candidate = pending & (np.max(np.abs(tail[k:] - tail[:-k]), axis=0) < 1e-9)
        with np.errstate(divide="ignore"):
            stable = np.sum(np.log(np.abs(2 * tail[-k:])), axis=0) < np.log(.99)
        p[candidate & stable] = k
        pending &= ~candidate
    return p


def smooth(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0, 1)
    return u**3 * (10 + u * (-15 + 6 * u))


def render(c: complex) -> Image.Image:
    x = (np.arange(SIZE) + .5) * 3.6 / SIZE - 1.8
    z = x[None, :] + 1j * x[::-1, None]
    live = np.ones(z.shape, bool)
    a = np.ones(z.shape, dtype=float)
    for k in range(CAP):
        z[live] = z[live]**2 + c
        gone = live & (np.abs(z) > 4)
        nu = k + 2 - np.log2(np.log(np.abs(z[gone])))
        a[gone] = 1 - np.exp(-np.maximum(nu, 0) / 12)
        live[gone] = False
        if not live.any():
            break
    return Image.fromarray(np.uint8(a * 255)).convert("RGB")


def runs(p: np.ndarray) -> list[list[int]]:
    b = np.r_[0, np.flatnonzero(np.diff(p)) + 1, len(p)]
    return [[int(p[i]), int(i), int(j - 1)] for i, j in zip(b[:-1], b[1:])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-gif", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    u = np.linspace(0, 1, FRAMES)
    acquire = smooth(u / .2)
    outward = smooth((u - .2) / .4)
    inward = smooth((u - .6) / .4)
    s = START_SCALE + (END_SCALE - START_SCALE) * (outward - inward)
    report = {
        "scope": "independent analytic reference, synthetic ratio; normalized progress, no metric timing or human ratings",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(), "numpy": np.__version__, "pillow": pillow_version,
        "ratio": list(RATIO), "target_turn_rad": TARGET_TURN,
        "scale_grid": [START_SCALE, END_SCALE, len(SCALES)], "frames": FRAMES,
        "render": {"size": SIZE, "iterations": CAP, "half_width": 1.8},
        "cases": [],
    }
    paths = []
    for name, blend in MODES:
        t = START_TURN + blend * (TARGET_TURN - START_TURN) * acquire
        final_t = START_TURN + blend * (TARGET_TURN - START_TURN)
        c = parameter(s, t)
        m = 1 - np.sqrt(1 - 4 * c)
        p = classify(parameter(SCALES, final_t))
        p2 = classify(parameter(SCALES, final_t), burn=16384)
        paths.append((name, c, t))
        report["cases"].append({
            "mode": name, "blend": blend, "settled_turn_rad": final_t,
            "max_scale_error": float(np.max(np.abs(-np.log(np.abs(m)) - s))),
            "max_turn_error": float(np.max(np.abs(np.angle(np.conj(m) * np.exp(-1j*t))))),
            "max_map_radius": float(np.max(np.abs(c))),
            "minimum_branch_margin": float(np.min(1 - m.real)),
            "period_counts": {str(int(k)): int(v) for k, v in zip(*np.unique(p, return_counts=True))},
            "period_runs": runs(p), "changed_with_double_burn": int(np.count_nonzero(p != p2)),
            "far_endpoint": [float(c[84].real), float(c[84].imag)],
            "far_endpoint_period": int(p[-1]),
        })
    (args.out / "reference-results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.no_gif:
        return
    font = ImageFont.load_default(size=14)
    header = ImageFont.load_default(size=17)
    W, H = 3 * (SIZE + 12) + 12, SIZE + 115
    frames = []
    labels = ["Off: authored turn", "Partial angular bias", "Spectral lock"]
    for i in range(FRAMES):
        canvas = Image.new("RGB", (W, H), "#111820")
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 9), "2:3 reference comparison | same scale gesture", font=header, fill="white")
        stage = "acquire" if i < 28 else "outward sweep" if i < 84 else "return"
        draw.text((12, 31), f"{stage}   S = {s[i]:+.3f}   (normalized time)", font=font, fill="#c3d0dd")
        for j, (_, c, t) in enumerate(paths):
            x = 12 + j * (SIZE + 12)
            draw.text((x, 55), labels[j], font=font, fill="#e8e8e8")
            canvas.paste(render(complex(c[i])), (x, 77))
            draw.text((x, 77 + SIZE + 5), f"T / π = {t[i]/math.pi:.3f}", font=font, fill="#d6e1e8")
        frames.append(canvas)
    frames[0].save(args.out / "spectral-lock-comparison.gif", save_all=True, append_images=frames[1:], duration=50, loop=0, optimize=True)
    frames[84].save(args.out / "spectral-lock-far-endpoint.png")


if __name__ == "__main__":
    main()
