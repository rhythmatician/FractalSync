#!/usr/bin/env python3
"""Matched offline Julia direct/perturbation/adaptive-block probe for #310.

Run through the repository venv. This requires GCC and libquadmath; binary128
reference preparation and fallback remain CPU research code, not runtime math.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile

import mpmath
from mpmath import mp
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from reproduce_julia_critical_zoom import colorize


ROOT = Path(__file__).resolve().parents[2]
BASE = complex(-0.743643887037151, 0.131825904205330)
DIAMETER = 0.009860138819832269
F64 = NDArray[np.float64]
METHODS = ("direct64", "perturbation", "blocks", "guarded_perturbation", "guarded_blocks")
COLUMNS = ("mu", "escape_n", "mu_lower", "mu_upper", "jumps", "fallback",
           "accepted", "quadratic_steps", "skipped_iterations", "rebases")


@dataclass(frozen=True)
class Case:
    name: str
    c_real: float
    c_imag: float
    diameter: float


@dataclass(frozen=True)
class Timing:
    reference_seconds: float
    blocks_seconds: float
    render_seconds: float
    total_seconds: float
    reference_length: int
    valid_blocks: int
    quadratic_steps: int
    skipped_iterations: int
    jumps: int
    rebases: int
    fallback_samples: int
    accepted_samples: int
    measured_total_seconds: list[float]


@dataclass(frozen=True)
class Comparison:
    unresolved_samples: int
    cap_disagreements: int
    escape_integer_mismatches: int
    smooth_error_median: float
    smooth_error_p95: float
    smooth_error_max: float
    smooth_error_above_1e_3_fraction: float
    mean_rgb_error: float
    rgb_error_above_one_level_fraction: float
    accepted_fraction: float
    max_accepted_mu_interval_width: float


@dataclass(frozen=True)
class Method:
    name: str
    timing: Timing
    total_speedup_over_direct64: float
    render_speedup_over_direct64: float
    comparison_to_direct64: Comparison


@dataclass(frozen=True)
class SampleMethod:
    name: str
    mu: float
    escape_n: int
    absolute_mu_error: float
    accepted: bool
    fallback: bool
    lower: float
    upper: float
    bracket_contains_reference: bool | None


@dataclass(frozen=True)
class HighPrecisionSample:
    index: int
    z_real: float
    z_imag: float
    reference_mu: float
    reference_escape_n: int
    reference_80_100_mu_difference: float
    methods: list[SampleMethod]


@dataclass(frozen=True)
class HighPrecisionSummary:
    samples: int
    accepted_probes: int
    accepted_bracket_violations: int
    max_accepted_mu_error: float
    max_direct64_mu_error: float
    max_perturbation_mu_error: float
    max_blocks_mu_error: float
    fallback_probes: int
    max_binary128_fallback_mu_error: float
    results: list[HighPrecisionSample]


@dataclass(frozen=True)
class CaseReport:
    case: Case
    methods: list[Method]
    high_precision: HighPrecisionSummary


def coordinates(index: int, case: Case, width: int, height: int) -> complex:
    y, x = divmod(index, width)
    return complex(case.diameter * ((x + .5) / width - .5),
                   case.diameter * ((height / 2.0 - y - .5) / width))


def high_precision_orbit(initial: complex, case: Case, cap: int, digits: int) -> tuple[float, int]:
    with mp.workdps(digits):
        # mp accepts these exact binary64 input values, not rounded decimal text.
        c = mp.mpc(case.c_real, case.c_imag)
        z = mp.mpc(initial.real, initial.imag)
        for n in range(cap):
            radius2 = z.real * z.real + z.imag * z.imag
            if radius2 >= 256:
                return float(n + 1 - mp.log(mp.log(mp.sqrt(radius2)), 2)), n
            z = z * z + c
        return float(cap), 0


def high_precision_checks(fields: dict[str, F64], case: Case, width: int,
                          height: int, cap: int) -> HighPrecisionSummary:
    base = fields["direct64"]
    selected = set(int(x) for x in np.linspace(0, width * height - 1, 12, dtype=int))
    for name in METHODS[1:]:
        field = fields[name]
        eligible = np.flatnonzero(field[:, 6] == 1) if name.startswith("guarded_") else np.arange(len(field))
        ordering = np.argsort(np.abs(field[eligible, 0] - base[eligible, 0]))
        selected.update(int(x) for x in eligible[ordering[-6:]])
    # Every observed integer mismatch if there are few; otherwise largest errors
    # plus the fixed uniform samples. This is a targeted check, not an exhaustive proof.
    mismatch = np.flatnonzero(fields["perturbation"][:, 1] != base[:, 1])
    if len(mismatch) <= 16:
        selected.update(int(x) for x in mismatch)
    results: list[HighPrecisionSample] = []
    accepted_errors: list[float] = []
    fallback_errors: list[float] = []
    accepted_count, violations = 0, 0
    method_max = {name: 0.0 for name in METHODS}
    for index in sorted(selected):
        z = coordinates(index, case, width, height)
        mu80, n80 = high_precision_orbit(z, case, cap, 80)
        mu100, n100 = high_precision_orbit(z, case, cap, 100)
        if n80 != n100 or abs(mu80 - mu100) > 1e-10:
            raise RuntimeError(f"80/100-digit reference did not stabilize: {case.name} pixel {index}")
        methods: list[SampleMethod] = []
        for name in METHODS:
            row = fields[name][index]
            accepted = bool(row[6])
            fallback = bool(row[5])
            error = abs(float(row[0]) - mu100)
            method_max[name] = max(method_max[name], error)
            contains = bool(float(row[2]) <= mu100 <= float(row[3]) and int(row[1]) == n100) if accepted else None
            if accepted:
                accepted_count += 1
                violations += int(not contains)
                accepted_errors.append(error)
            if fallback:
                fallback_errors.append(error)
            methods.append(SampleMethod(name, float(row[0]), int(row[1]), error,
                                        accepted, fallback, float(row[2]), float(row[3]), contains))
        results.append(HighPrecisionSample(index, z.real, z.imag, mu100, n100,
                                           abs(mu80 - mu100), methods))
    return HighPrecisionSummary(len(results), accepted_count, violations,
                                max(accepted_errors, default=0.0), method_max["direct64"],
                                method_max["perturbation"], method_max["blocks"],
                                len(fallback_errors), max(fallback_errors, default=0.0), results)


def validate_worst_fallback(source: Path, case: Case, index: int, width: int, height: int,
                            cap: int, recorded_mu: float, reference_mu: float) -> dict[str, str | float | int | list[str]]:
    """Rerun one native pixel and independently escalate the oracle precision."""
    scratch = Path(tempfile.mkdtemp(prefix="fractalsync-fallback-validation-"))
    wrapper, binary, config = scratch / "pixel.cpp", scratch / "pixel", scratch / "config.txt"
    # Reuse the actual native fallback implementation, but recompute its camera
    # coordinates from the recorded index and print their exact binary64 values.
    wrapper.write_text(
        '#pragma GCC diagnostic ignored "-Wreturn-type"\n'
        '#define main offline_probe_main\n'
        f'#include {json.dumps(str(source))}\n'
        '#undef main\n'
        'int main(int argc, char** argv) {\n'
        '    if (argc != 3) return 2;\n'
        '    Config cfg; double cr, ci; std::ifstream in(argv[1]);\n'
        '    in >> cr >> ci >> cfg.diameter >> cfg.width >> cfg.height >> cfg.cap\n'
        '       >> cfg.degree >> cfg.max_block >> cfg.radius; cfg.c = {cr, ci};\n'
        '    int index = std::stoi(argv[2]), x = index % cfg.width, y = index / cfg.width;\n'
        '    C z(cfg.diameter * ((x + .5) / cfg.width - .5),\n'
        '        cfg.diameter * ((cfg.height / 2.0 - y - .5) / cfg.width));\n'
        '    Result r = direct128(z, cfg);\n'
        '    std::cout << std::hexfloat << cr << " " << ci << " " << z.real() << " " << z.imag()\n'
        '              << std::defaultfloat << " " << std::setprecision(17) << r.mu << " " << r.escape_n << "\\n";\n'
        '    return 0;\n'
        '}\n', encoding="utf-8")
    subprocess.run(["g++", "-std=c++17", "-O3", "-ffp-contract=off", str(wrapper),
                    "-lquadmath", "-o", str(binary)], check=True, capture_output=True)
    write_config(config, case, width, height, cap, 4, 64, .0625)
    native = subprocess.run([str(binary), str(config), str(index)], check=True,
                            text=True, capture_output=True).stdout.split()
    z = coordinates(index, case, width, height)
    expected_hex = [value.hex() for value in (case.c_real, case.c_imag, z.real, z.imag)]
    native_hex = [float.fromhex(value).hex() for value in native[:4]]
    native_mu, native_n = float(native[4]), int(float(native[5]))
    if native_hex != expected_hex or native_mu != recorded_mu:
        raise RuntimeError("Native fallback rerun did not reproduce exact inputs and result")

    def explicit_orbit(digits: int) -> tuple[str, int]:
        with mp.workdps(digits):
            re, im = mp.mpf(z.real), mp.mpf(z.imag)
            cr, ci = mp.mpf(case.c_real), mp.mpf(case.c_imag)
            for n in range(cap):
                radius2 = re * re + im * im
                if radius2 >= 256:
                    return mp.nstr(n + 1 - mp.log(mp.log(mp.sqrt(radius2)), 2), digits), n
                re, im = re * re - im * im + cr, 2 * re * im + ci
            return str(cap), 0

    mu160, n160 = explicit_orbit(160)
    mu200, n200 = explicit_orbit(200)
    with mp.workdps(220):
        difference = abs(mp.mpf(mu160) - mp.mpf(mu200))
        native_error = abs(mp.mpf(native_mu) - mp.mpf(mu200))
        if n160 != n200 or difference > mp.mpf("1e-100") or float(mu200) != reference_mu:
            raise RuntimeError("Escalated fallback reference did not converge to the prior reference")
        return {
            "case": case.name, "pixel_index": index,
            "hex_input_order": ["c_real", "c_imag", "z_real", "z_imag"],
            "python_binary64_input_hex": expected_hex, "native_binary64_input_hex": native_hex,
            "native_binary128_mu": native_mu, "recorded_binary128_mu": recorded_mu,
            "native_binary128_escape_n": native_n,
            "reference_160_mu": mu160, "reference_200_mu": mu200,
            "reference_160_200_absolute_difference": mp.nstr(difference, 20),
            "reference_escape_n": n200,
            "binary128_mu_error_against_200_digits": mp.nstr(native_error, 30),
            "validation": "Exact hexadecimal binary64 input match; native fallback rerun reproduces recorded result; independent scalar real/imaginary recurrence agrees at160/200 digits and with original80/100-digit rounded reference",
        }


def compare(field: F64, reference: F64, cap: int) -> Comparison:
    joint = (field[:, 0] < cap) & (reference[:, 0] < cap)
    error = np.abs(field[joint, 0] - reference[joint, 0])
    rgb = np.rint(colorize(field[:, 0], cap, 1000))
    base_rgb = np.rint(colorize(reference[:, 0], cap, 1000))
    rgb_error = np.abs(rgb - base_rgb)
    accepted = field[:, 6] == 1
    return Comparison(
        int(np.sum(field[:, 0] >= cap)),
        int(np.sum((field[:, 0] >= cap) != (reference[:, 0] >= cap))),
        int(np.sum(field[:, 1] != reference[:, 1])),
        float(np.median(error)) if len(error) else 0,
        float(np.percentile(error, 95)) if len(error) else 0,
        float(np.max(error)) if len(error) else 0,
        float(np.mean(error > .001)) if len(error) else 0,
        float(np.mean(rgb_error)), float(np.mean(np.max(rgb_error, axis=1) > 1)),
        float(np.mean(accepted)),
        float(np.max(field[accepted, 3] - field[accepted, 2])) if np.any(accepted) else 0,
    )


def write_config(path: Path, case: Case, width: int, height: int, cap: int,
                  degree: int, max_block: int, radius: float) -> None:
    path.write_text(f"{case.c_real:.17g} {case.c_imag:.17g} {case.diameter:.17g} "
                    f"{width} {height} {cap} {degree} {max_block} {radius:.17g}\n", encoding="utf-8")


def run_methods(binary: Path, config: Path, output: Path, repeats: int) -> tuple[dict[str, F64], dict[str, Timing]]:
    samples: dict[str, list[dict[str, float]]] = {name: [] for name in METHODS}
    fields: dict[str, F64] = {}
    # Rotate method order across repeats to avoid always measuring the same
    # method first. Timings are native preparation + render, excluding process
    # startup, compilation, binary field serialization, and independent checks.
    for repetition in range(repeats):
        order = METHODS[repetition % len(METHODS):] + METHODS[:repetition % len(METHODS)]
        for name in order:
            completed = subprocess.run([str(binary), str(config), name, str(output)], check=True,
                                       text=True, capture_output=True)
            stats: dict[str, float] = json.loads(completed.stdout)
            field = np.fromfile(output, dtype=np.float64).reshape(-1, len(COLUMNS))
            if name in fields and not np.array_equal(field, fields[name]):
                raise RuntimeError(f"Non-deterministic output from {name}")
            fields[name] = field
            samples[name].append(stats)
    timings: dict[str, Timing] = {}
    for name, runs in samples.items():
        timing = {key: float(statistics.median(run[key] for run in runs)) for key in runs[0]}
        timings[name] = Timing(
            timing["reference_seconds"], timing["blocks_seconds"], timing["render_seconds"], timing["total_seconds"],
            int(timing["reference_length"]), int(timing["valid_blocks"]), int(timing["quadratic_steps"]),
            int(timing["skipped_iterations"]), int(timing["jumps"]), int(timing["rebases"]),
            int(timing["fallback_samples"]), int(timing["accepted_samples"]),
            [run["total_seconds"] for run in runs],
        )
    return fields, timings


def make_panel(fields: dict[str, F64], width: int, height: int, cap: int, degree: int, path: Path) -> None:
    labels = [("direct64", "Direct binary64"), ("perturbation", "Reference perturbation"),
              ("blocks", f"Adaptive degree-{degree} blocks"),
              ("guarded_perturbation", "Guarded perturbation + fallback"),
              ("guarded_blocks", "Guarded blocks + fallback")]
    scale, title = 2, 38
    panel = Image.new("RGB", (width * scale * 3, (height * scale + title) * 2), "#111820")
    draw = ImageDraw.Draw(panel)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    for index, (key, label) in enumerate(labels):
        pixels = np.rint(colorize(fields[key][:, 0], cap, 1000)).astype(np.uint8).reshape(height, width, 3)
        rendered = Image.fromarray(pixels).resize((width * scale, height * scale), Image.Resampling.NEAREST)
        x, y = (index % 3) * width * scale, (index // 3) * (height * scale + title)
        draw.text((x + 7, y + 10), label, fill="white", font=font)
        panel.paste(rendered, (x, y + title))
    # Keep a visibly labelled difference map; disagreement does not by itself
    # establish which finite-precision method is closer to exact-real truth.
    delta = np.abs(fields["blocks"][:, 0] - fields["direct64"][:, 0])
    error_rgb = np.zeros((width * height, 3), dtype=np.uint8)
    error_rgb[:, 0] = np.minimum(255, np.log1p(delta / 1e-9) * 8).astype(np.uint8)
    error_rgb[:, 1] = (delta > .001).astype(np.uint8) * 120
    x, y = 2 * width * scale, height * scale + title
    draw.text((x + 7, y + 10), "Blocks vs direct64 disagreement", fill="white", font=font)
    panel.paste(Image.fromarray(error_rgb.reshape(height, width, 3)).resize(
        (width * scale, height * scale), Image.Resampling.NEAREST), (x, y + title))
    path.parent.mkdir(parents=True, exist_ok=True)
    panel.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--height", type=int, default=120)
    parser.add_argument("--cap", type=int, default=10000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--degree", type=int, default=4)
    parser.add_argument("--max-block", type=int, default=64)
    parser.add_argument("--radius", type=float, default=.0625)
    parser.add_argument("--case", action="append", choices=("deep_fixture", "400x_from_width_3_2",
                        "real_offset_plus_1e_8", "real_offset_minus_1e_8", "faster_escaping_control", "width_1e_6"))
    parser.add_argument("--output", type=Path, default=ROOT / "formal/checks/julia-perturbation-blocks-results.json")
    parser.add_argument("--image", type=Path,
                        default=ROOT / "docs/research/assets/julia-perturbation-blocks/comparison.png")
    args = parser.parse_args()
    if min(args.width, args.height, args.cap, args.repeats) < 1 or not 2 <= args.degree <= 8:
        parser.error("Positive dimensions, cap, repeats and degree between 2 and 8 are required.")
    if args.max_block < 2 or args.max_block & (args.max_block - 1) or args.radius <= 0:
        parser.error("max-block must be a power of two >=2 and radius must be positive.")
    cases = [Case("deep_fixture", BASE.real, BASE.imag, DIAMETER),
             Case("400x_from_width_3_2", BASE.real, BASE.imag, .008),
             Case("real_offset_plus_1e_8", BASE.real + 1e-8, BASE.imag, DIAMETER),
             Case("real_offset_minus_1e_8", BASE.real - 1e-8, BASE.imag, DIAMETER),
             Case("faster_escaping_control", -.8, .2, DIAMETER),
             Case("width_1e_6", BASE.real, BASE.imag, 1e-6)]
    if args.case:
        cases = [case for case in cases if case.name in args.case]
    scratch = Path(tempfile.mkdtemp(prefix="fractalsync-perturbation-blocks-"))
    binary = scratch / "probe"
    source = Path(__file__).with_suffix(".cpp").resolve()
    compiler = ["g++", "-std=c++17", "-O3", "-ffp-contract=off", "-Wall", "-Wextra", "-Wpedantic"]
    subprocess.run([*compiler, str(source), "-lquadmath", "-o", str(binary)], check=True)
    reports: list[CaseReport] = []
    image_metadata: dict[str, str] | None = None
    for case in cases:
        config, output = scratch / "config.txt", scratch / "field.bin"
        write_config(config, case, args.width, args.height, args.cap, args.degree, args.max_block, args.radius)
        fields, timings = run_methods(binary, config, output, args.repeats)
        print(f"{case.name}: native timings complete; checking precision", flush=True)
        methods = [Method(name, timings[name], timings["direct64"].total_seconds / timings[name].total_seconds,
                          timings["direct64"].render_seconds / timings[name].render_seconds,
                          compare(fields[name], fields["direct64"], args.cap)) for name in METHODS]
        checks = high_precision_checks(fields, case, args.width, args.height, args.cap)
        if checks.accepted_bracket_violations:
            raise RuntimeError(f"Accepted error brackets failed independent checks in {case.name}")
        reports.append(CaseReport(case, methods, checks))
        if case.name == "deep_fixture":
            make_panel(fields, args.width, args.height, args.cap, args.degree, args.image)
            try:
                display_path = str(args.image.relative_to(ROOT))
            except ValueError:
                display_path = str(args.image)
            image_metadata = {"path": display_path, "sha256": hashlib.sha256(args.image.read_bytes()).hexdigest()}
        print(f"{case.name}: {checks.samples} precision samples, {checks.accepted_probes} accepted brackets; "
              f"block total speedup {methods[-1].total_speedup_over_direct64:.4g}x", flush=True)
    fallback_candidates = [(method.absolute_mu_error, case.case, sample, method)
                           for case in reports for sample in case.high_precision.results
                           for method in sample.methods if method.fallback]
    fallback_validation: dict[str, str | float | int | list[str]] | None = None
    if fallback_candidates:
        _, worst_case, worst_sample, worst_method = max(fallback_candidates, key=lambda item: item[0])
        fallback_validation = validate_worst_fallback(source, worst_case, worst_sample.index,
                                                      args.width, args.height, args.cap,
                                                      worst_method.mu, worst_sample.reference_mu)
    report = {
        "schema_version": 1,
        "issue": "https://github.com/rhythmatician/FractalSync/issues/310",
        "sampling": {"width": args.width, "height": args.height, "supersample": 1,
                     "cap": args.cap, "escape_radius": 16, "palette_offset": 1000,
                     "smooth_count_tolerance": .001, "timing_repeats": args.repeats,
                     "degree": args.degree, "max_block": args.max_block,
                     "base_perturbation_domain_radius": args.radius, "local_relative_tail": 1e-15},
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "numpy": np.__version__, "mpmath": mpmath.__version__,
                        "compiler": subprocess.run(["g++", "--version"], check=True, text=True,
                                                   capture_output=True).stdout.splitlines()[0],
                        "compiler_flags": " ".join(compiler[1:]) + " -lquadmath",
                        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()},
        "mathematics": {
            "reference": "A[0]=0; A[m+1]=A[m]^2+c, using binary128 with a propagated conditional roundoff radius",
            "perturbation": "delta[m+1]=2*A[m]*delta[m]+delta[m]^2; c is fixed throughout a pixel orbit",
            "critical_step": "m=0 always takes the quadratic perturbation step; no linear block crosses it",
            "rebase": "If |A[m]+delta|<|delta| or reference ends, use delta_new=A[m]+delta, m=0; retain original n and error radius",
            "blocks": "Aligned dyadic compositions at reference indices 1+k*L, lengths 2^j up to max_block; select longest eligible length greater than degree",
            "polynomial": "F(delta)=sum[p_j*(delta/r)^j,j=1..d]+R; |R|<=K*|delta/r|^(d+1) on |delta|<=r",
            "composition": "First child image disk fits the second child domain; composed finite coefficients retain degree d, discarded coefficients and both child tails contribute to K",
            "accuracy_eligibility": "K*s^(d+1)<=1e-15*|p_1|*s on the selected input disk; this local criterion is additional to whole-orbit error transport",
            "bailout": "All skipped intermediate modulus upper bounds are <16; chart exit alone never signals escape",
            "guard": "Transport incoming error, coefficient balls, tail and arithmetic allowance; accept only first escape lower modulus>=16 and smooth-count interval width<=.001",
            "fallback": "Restart the original pixel orbit in binary128 when guarded path cannot decide; report its cost and do not mark fallback as guard-accepted",
        },
        "limits": [
            "Offline scalar CPU prototype; none of this establishes a GPU or real-time speedup, and it is outside runtime/training imports.",
            "This is a matched center-zero viewport experiment, not the recovered exact Lateralus frame or a representative recorded audio trajectory.",
            "The named nearby parameter cases are separate frozen-c frames; reference and block setup is rebuilt and charged for every frame. No parameter cache reuse is claimed.",
            "Reference binary128, long-double coefficient balls, and binary64 guard arithmetic use engineering allowances. They are conditional numerical guards, not verified IEEE interval arithmetic or Lean-certified implementations.",
            "Binary128 fallback is a high-precision point computation, not an interval certificate. Independent 80/100-digit targeted checks test it but do not prove every fallback pixel.",
            "The worst sampled binary128 fallback is independently rerun with exact hexadecimal input matching and scalar160/200-digit orbits. Any fallback error above .001 disproves a whole-image fidelity guarantee for this prototype.",
            "Direct binary64 is a matched performance/reference image, not exact-real truth; discrepancies are separately investigated against 80/100-digit orbits with the same exact binary64 inputs.",
            "Precision samples combine 12 uniformly spaced indices and 6 greatest discrepancies for each unguarded method or accepted guarded subset, plus all perturbation integer mismatches if at most16. They are not an exhaustive high-precision render.",
            "accepted_probes and fallback_probes count method/pixel pairs; the same pixel may be checked in both guarded methods. A zero maximum with zero probes provides no fallback evidence.",
            "Unresolved-at-cap means no escape detected within the cap, not membership in a Julia or filled Julia set.",
            "Native total timing includes per-frame reference and block preparation, speculative steps, guards, rebasing and full restart fallback; it excludes compilation, process launch, file serialization and independent high-precision validation.",
            "Render-only timing assumes the corresponding prepared data is already available. Total timing rebuilds it per frame and is the primary varying-parameter comparison.",
            "Operation counts are descriptive rather than calibrated hardware costs; polynomial evaluation, block lookup and guard overhead are present in measured timings.",
            "Only smooth escape colors are compared. Stripe averages, derivative-based lighting, distance estimates and other skipped-state observables need their own block summaries/error bounds.",
            "The width_1e_6 case is a depth/coherence control. One chosen view does not establish behavior across detailed boundary views or a zoom trajectory.",
        ],
        "cases": [asdict(case) for case in reports],
        "worst_fallback_validation": fallback_validation,
        "image": image_metadata,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
