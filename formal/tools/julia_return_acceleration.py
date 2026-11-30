#!/usr/bin/env python3
"""Offline #310 return-map rendering experiment; no runtime/training imports.

Requirements: Python, numpy, Pillow, mpmath, and g++ (C++17). Run from repo root:

    python formal/tools/julia_return_acceleration.py

The C++ probe compares the same sampled viewport and escape/color convention.
Polynomial coefficients and truncation majorants use outward mpmath.iv
arithmetic. The C++ propagation includes conservative roundoff allowances, but
is NOT a verified IEEE certificate. Its acceptance/fallback rates are measured
research evidence under those budgets. Production stripes, distance estimates,
normals, supersampling and GPU throughput are outside this probe.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile
import time

import mpmath
from mpmath import iv, mp
from mpmath.ctx_iv import ivmpf
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from reproduce_julia_critical_zoom import colorize

F64 = NDArray[np.float64]
ROOT = Path(__file__).resolve().parents[2]
BASE = complex(-0.743643887037151, 0.131825904205330)
DIAMETER = 0.009860138819832269


@dataclass(frozen=True)
class Case:
    name: str
    c_real: float
    c_imag: float
    diameter: float
    block: int


@dataclass(frozen=True)
class Coefficient:
    real: float
    imag: float
    error: float


@dataclass(frozen=True)
class Block:
    degree: int
    radius: float
    intermediate_modulus_upper: float
    residual_majorant: float
    coefficients: list[Coefficient]
    construction_seconds: float


@dataclass(frozen=True)
class Work:
    seconds: float
    quadratic_steps: int
    polynomial_muls: int
    error_work_units: int
    jumps: int
    fallback_samples: int
    accepted_samples: int


@dataclass(frozen=True)
class Comparison:
    samples: int
    capped_samples: int
    cap_classification_disagreements: int
    equal_escape_iteration_fraction: float
    smooth_count_absolute_error_median: float
    smooth_count_absolute_error_p95: float
    smooth_count_absolute_error_max: float
    smooth_count_error_above_0_001_fraction: float
    rgb_mae_8bit: float
    rgb_error_above_1_fraction: float
    accepted_samples_error_max: float
    accepted_bracket_width_max: float


@dataclass(frozen=True)
class Method:
    name: str
    degree: int
    work: Work
    timing_repeats: int
    speedup_vs_direct64: float
    arithmetic_proxy_ratio_vs_direct64: float
    comparison: Comparison


@dataclass(frozen=True)
class Precision:
    rounded32_parameter_real: float
    rounded32_parameter_imag: float
    parameter_rounding_norm: float
    distinct_initial_coordinates_float32: int
    distinct_first_images_float64: int
    distinct_first_images_float32: int
    first_image_equals_c_samples_float32: int


@dataclass(frozen=True)
class CaseReport:
    case: Case
    critical_radius2_crossing_binary64: int | None
    precision: Precision
    blocks: list[Block]
    methods: list[Method]
    high_precision_samples: list[dict[str, int | float | bool]]


def interval_upper(value: ivmpf) -> float:
    """Convert an interval upper endpoint to an outward binary64 bound."""
    return math.nextafter(float(value.b), math.inf)


def make_block(case: Case, degree: int) -> Block:
    start = time.perf_counter()
    iv.dps = 100
    radius = math.nextafter(case.diameter * 5 / 8, math.inf)
    r, c = iv.mpf(radius), iv.mpc(case.c_real, case.c_imag)
    m = degree // 2
    p = [c, iv.mpc(r * r)] + [iv.mpc(0) for _ in range(m - 1)]
    majorant = iv.mpf(0)
    intermediate = 0.0
    for n in range(1, case.block + 1):
        coefficient_sum = sum((abs(value) for value in p), iv.mpf(0))
        intermediate = max(intermediate, interval_upper(coefficient_sum + majorant))
        if n == case.block:
            break
        square = [iv.mpc(0) for _ in range(2 * m + 1)]
        for j, first in enumerate(p):
            for k, second in enumerate(p):
                square[j + k] += first * second
        tail = sum((abs(value) for value in square[m + 1:]), iv.mpf(0))
        majorant = tail + 2 * coefficient_sum * majorant + majorant * majorant
        p = square[:m + 1]
        p[0] += c
    coefficients: list[Coefficient] = []
    for value in p:
        center = complex(float(value.real.mid), float(value.imag.mid))
        error = interval_upper(abs(value - iv.mpc(center.real, center.imag)))
        coefficients.append(Coefficient(center.real, center.imag, error))
    return Block(degree, radius, intermediate, interval_upper(majorant),
                 coefficients, time.perf_counter() - start)


def write_config(path: Path, case: Case, block: Block, width: int, height: int, cap: int) -> None:
    header = [case.c_real, case.c_imag, block.radius, case.diameter, case.block,
              block.degree, width, height, cap, block.intermediate_modulus_upper,
              block.residual_majorant]
    rows = [" ".join(str(value) for value in header)]
    rows += [f"{q.real:.17g} {q.imag:.17g} {q.error:.17g}" for q in block.coefficients]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def compare(field: F64, reference: F64, cap: int) -> Comparison:
    mu, ref = field[:, 0], reference[:, 0]
    error = np.abs(mu - ref)
    both = (mu < cap) & (ref < cap)
    escaped_error = error[both]
    rgb = np.rint(colorize(mu, cap, 1000))
    ref_rgb = np.rint(colorize(ref, cap, 1000))
    rgb_error = np.abs(rgb - ref_rgb)
    accepted = field[:, 5] > 0
    return Comparison(
        int(mu.size), int(np.count_nonzero(mu >= cap)),
        int(np.count_nonzero((mu >= cap) != (ref >= cap))),
        float(np.mean(field[:, 1] == reference[:, 1])),
        float(np.median(escaped_error)) if escaped_error.size else 0.0,
        float(np.quantile(escaped_error, .95)) if escaped_error.size else 0.0,
        float(np.max(escaped_error)) if escaped_error.size else 0.0,
        float(np.mean(error > .001)), float(np.mean(rgb_error)),
        float(np.mean(np.max(rgb_error, axis=1) > 1)),
        float(np.max(error[accepted])) if np.any(accepted) else 0.0,
        float(np.max(field[:, 2])),
    )


def precision_probe(case: Case, width: int, height: int) -> Precision:
    x = case.diameter * ((np.arange(width) + .5) / width - .5)
    y = case.diameter * ((height / 2 - np.arange(height) - .5) / width)
    x64 = np.broadcast_to(x, (height, width)).ravel()
    y64 = np.broadcast_to(y[:, None], (height, width)).ravel()
    first64 = np.stack((x64*x64-y64*y64+case.c_real, 2*x64*y64+case.c_imag), axis=1)
    xr, yi = x64.astype(np.float32), y64.astype(np.float32)
    cr, ci = np.float32(case.c_real), np.float32(case.c_imag)
    real = xr * xr - yi * yi + cr
    imag = np.float32(2) * xr * yi + ci
    return Precision(
        float(cr), float(ci), abs(complex(float(cr), float(ci)) - complex(case.c_real, case.c_imag)),
        int(np.unique(np.stack((xr, yi), axis=1), axis=0).shape[0]),
        int(np.unique(first64, axis=0).shape[0]),
        int(np.unique(np.stack((real, imag), axis=1), axis=0).shape[0]),
        int(np.count_nonzero((real == cr) & (imag == ci))),
    )


def high_precision_samples(fields: dict[str, F64], case: Case, width: int,
                           height: int, cap: int) -> list[dict[str, int | float | bool]]:
    """Check deliberately difficult samples against 80/100-digit point orbits.

    The exact binary64 c and initial coordinate are converted directly from
    Python floats, not from their decimal printouts. This is numerical evidence,
    not a substitute for verified floating-point error budgets.
    """
    reference, guarded = fields["direct64"], fields["guarded_16"]
    accepted = guarded[:, 5] > 0
    discrepancy = np.abs(reference[:, 0] - guarded[:, 0])
    worst = np.argsort(np.where(accepted, discrepancy, -1))[-8:]
    uniform = np.linspace(0, width * height - 1, 12, dtype=int)
    ids = np.unique(np.concatenate((worst, uniform)))
    results: list[dict[str, int | float | bool]] = []
    for index in ids:
        x, y = int(index) % width, int(index) // width
        real = case.diameter * ((x + .5) / width - .5)
        imag = case.diameter * ((height / 2 - y - .5) / width)
        estimates: list[float] = []
        for digits in (80, 100):
            with mp.workdps(digits):
                z, c = mp.mpc(real, imag), mp.mpc(case.c_real, case.c_imag)
                value = mp.mpf(cap)
                for n in range(cap):
                    if abs(z) >= 16:
                        value = n + 1 - mp.log(mp.log(abs(z)), 2)
                        break
                    z = z*z+c
                estimates.append(float(value))
        if abs(estimates[0] - estimates[1]) > 1e-10:
            raise AssertionError("80/100-digit point orbits disagree at the comparison tolerance")
        truth = estimates[1]
        row: dict[str, int | float | bool] = {
            "index": int(index), "x": x, "y": y, "reference_mu_100digits": truth,
            "reference_80_vs_100_difference": abs(estimates[0] - truth),
            "guarded_degree16_accepted": bool(accepted[index]),
            "guarded_degree16_claimed_bracket_width": float(guarded[index, 2]),
        }
        for key in ("direct64", "direct32", "parameter32", "polynomial_12", "polynomial_16", "guarded_16"):
            row[key + "_mu"] = float(fields[key][index, 0])
            row[key + "_abs_error"] = abs(float(fields[key][index, 0]) - truth)
        results.append(row)
    return results


def critical_escape(case: Case, cap: int) -> int | None:
    z, c = 0j, complex(case.c_real, case.c_imag)
    for n in range(1, cap + 1):
        z = z * z + c
        if abs(z) > 2:
            return n
    return None


def run_method(binary: Path, config: Path, method: str, output: Path, repeats: int) -> tuple[F64, Work]:
    times: list[float] = []
    stats: dict[str, int | float] = {}
    for _ in range(repeats):
        result = subprocess.run([str(binary), str(config), method, str(output)],
                                check=True, capture_output=True, text=True)
        stats = json.loads(result.stdout)
        times.append(float(stats["seconds"]))
    work = Work(statistics.median(times), int(stats["quadratic_steps"]),
                int(stats["polynomial_muls"]), int(stats["error_work_units"]),
                int(stats["jumps"]), int(stats["fallback_samples"]), int(stats["accepted_samples"]))
    return np.fromfile(output, dtype=np.float64).reshape(-1, 7), work


def make_panel(fields: dict[str, F64], width: int, height: int, cap: int, path: Path) -> None:
    labels = [
        ("direct64", "Direct binary64 / 10,000"),
        ("cap500", "Same c / 500 iterations"),
        ("direct32", "Binary32 / 10,000"),
        ("global_quadratic", "Naive global quadratic"),
        ("polynomial_16", "Degree 16 / unguarded"),
        ("guarded_16", "Degree 16 / guarded + fallback"),
    ]
    scale, title = 2, 38
    panel = Image.new("RGB", (width * scale * 3, (height * scale + title) * 2), "#111820")
    draw = ImageDraw.Draw(panel)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    for index, (key, label) in enumerate(labels):
        pixels = np.rint(colorize(fields[key][:, 0], cap, 1000)).astype(np.uint8).reshape(height, width, 3)
        image = Image.fromarray(pixels).resize((width * scale, height * scale), Image.Resampling.NEAREST)
        x = (index % 3) * width * scale
        y = (index // 3) * (height * scale + title)
        draw.text((x + 8, y + 10), label, fill="white", font=font)
        panel.paste(image, (x, y + title))
    path.parent.mkdir(parents=True, exist_ok=True)
    panel.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--height", type=int, default=120)
    parser.add_argument("--cap", type=int, default=10000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "formal/checks/julia-return-acceleration-results.json")
    parser.add_argument("--image", type=Path,
                        default=ROOT / "docs/research/assets/julia-return-acceleration/comparison.png")
    args = parser.parse_args()
    if min(args.width, args.height, args.cap, args.repeats) < 1:
        parser.error("Dimensions, cap and repeats must be positive.")
    if args.height * 4 != args.width * 3:
        parser.error("The recorded covering radius assumes a 4:3 viewport.")
    cases = [
        Case("deep_fixture", BASE.real, BASE.imag, DIAMETER, 39),
        Case("400x_from_width_3_2", BASE.real, BASE.imag, .008, 39),
        Case("real_offset_plus_1e_8", BASE.real + 1e-8, BASE.imag, DIAMETER, 39),
        Case("real_offset_minus_1e_8", BASE.real - 1e-8, BASE.imag, DIAMETER, 39),
        Case("faster_escaping_control", -.8, .2, DIAMETER, 3),
    ]
    scratch = Path(tempfile.mkdtemp(prefix="fractalsync-julia-return-"))
    binary = scratch / "julia-return-probe"
    source = Path(__file__).with_suffix(".cpp")
    subprocess.run(["g++", "-std=c++17", "-O3", "-ffp-contract=off", str(source), "-o", str(binary)], check=True)
    reports: list[CaseReport] = []
    for case in cases:
        blocks = [make_block(case, degree) for degree in (2, 4, 8, 12, 16)]
        cfg = scratch / "config.txt"
        output = scratch / "field.bin"
        write_config(cfg, case, blocks[0], args.width, args.height, args.cap)
        reference, base_work = run_method(binary, cfg, "direct64", output, args.repeats)
        fields = {"direct64": reference}
        methods: list[Method] = []
        requests = [(name, blocks[0]) for name in
                    ("direct64", "cap500", "cap1024", "parameter32", "direct32", "global_quadratic")]
        requests += [(name, block) for block in blocks for name in ("polynomial", "guarded")]
        for name, block in requests:
            write_config(cfg, case, block, args.width, args.height, args.cap)
            if name == "direct64":
                field, work = reference, base_work
            else:
                field, work = run_method(binary, cfg, name, output, args.repeats)
            key = f"{name}_{block.degree}" if name in ("polynomial", "guarded") else name
            fields[key] = field
            arithmetic = work.quadratic_steps + work.polynomial_muls
            methods.append(Method(name, block.degree, work, args.repeats,
                                  base_work.seconds / work.seconds,
                                  arithmetic / base_work.quadratic_steps,
                                  compare(field, reference, args.cap)))
        if case.name == "deep_fixture":
            make_panel(fields, args.width, args.height, args.cap, args.image)
        reports.append(CaseReport(case, critical_escape(case, args.cap),
                                  precision_probe(case, args.width, args.height), blocks, methods,
                                  high_precision_samples(fields, case, args.width, args.height, args.cap)))
        print(case.name, "completed", flush=True)
    report = {
        "schema_version": 1,
        "issue": "https://github.com/rhythmatician/FractalSync/issues/310",
        "sampling": {"width": args.width, "height": args.height, "supersample": 1,
                     "cap": args.cap, "escape_radius": 16, "palette_offset": 1000,
                     "smooth_count_tolerance": .001, "timing_repeats": args.repeats},
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "numpy": np.__version__, "mpmath": mpmath.__version__,
                        "compiler_flags": "g++ -std=c++17 -O3 -ffp-contract=off"},
        "mathematics": {
            "variable": "x=(z/r)^2; F_N(z)=P_N(x)+x^(m+1)*Q_N(x), physical degree 2m",
            "tail_recurrence": "M_next=T+2*S*M+M^2, S=sum abs(p_j), T=sum abs(square_j) for j>m",
            "pointwise_tail": "abs(residual)<=M_N*abs(z/r)^(2m+2) on abs(z)<=r",
            "intermediate_guard": "sum abs(p_j)+M_j < escape_radius for every skipped iterate",
            "endpoint_error_transport": "local polynomial Lipschitz bound * incoming error + pointwise tail + coefficient enclosure + arithmetic allowance",
            "observable_guard": "Every earlier upper modulus below16; first escape lower modulus>=16; smooth count interval width<=0.001",
            "fallback": "Recompute full original direct binary64 orbit from initial pixel when the guard cannot decide or cap is reached",
        },
        "limits": [
            "These five chosen cases are research probes, not a representative trajectory or GPU benchmark.",
            "The exact user-reported failed Lateralus frame was not recovered; source inspection is not a diagnosis of that specific frame.",
            "The default renderer sends500iterations, shadercaps1024, uses float uniforms, no default supersampling, and computes stripe/derivative/lighting observables omitted here.",
            "The mp.iv polynomial/tail build uses100 decimal digits; its numerical instances trust Python/mpmath independently of Lean.",
            "C++ roundoff budgets are conservative engineering allowances, not formally verified IEEE enclosures. Accepted means passed this conditional probe guard.",
            "Direct binary64 is a matched numerical reference, not exact-real truth for every sensitive boundary sample.",
            "Smooth-count median/p95/max comparisons use samples escaped by both methods; cap disagreements are counted separately. RGB metrics include all samples.",
            "Binary32 probes cast the common initial grid and parameter to float32 and emulate separate real/imaginary recurrence operations; they do not reproduce every GPU coordinate/lighting instruction.",
            "Per case, independent80/100-digit spot checks use12 uniform samples and8 greatest accepted degree16 disagreements versus direct64, deduplicated. Their exact inputs are the same binary64 c and initial coordinates.",
            "Timing includes orbit/guard work and fixed record output, excludes shared coefficient build. CPU timings do not establish browser/GPU speedup.",
            "Arithmetic proxy counts quadratic updates and complex polynomial multiplies equally and excludes guard overhead; it is not a hardware operation count.",
            "Production shading depends on skipped intermediate states and derivatives; preserving escape colors alone is insufficient for full renderer fidelity.",
        ],
        "cases": [asdict(result) for result in reports],
        "image": {"path": str(args.image.relative_to(ROOT)), "sha256": hashlib.sha256(args.image.read_bytes()).hexdigest()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
