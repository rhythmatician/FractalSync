#!/usr/bin/env python3
"""Offline #310 parameter-disk reuse probe; no runtime or training imports.

Run from the repository root:

    python formal/tools/julia_parameter_reuse.py

The parameter is constant during each 39-step orbit and changes between frames.
The physical z disk and return count stay fixed. With x=(z/r)^2 and d=c-c0,
retain x degree <= m and d degree <= p in the exact return polynomial. A
100-digit outward interval computation encloses its coefficients. Evaluation
of the coefficient polynomials in d is then preparation work once per frame.

For |x|<=1, |d|<=h, put u=d/h. Write the remainder as

    x^(m+1) A(x,u) + u^(p+1) B(x,u).

If a,b bound the coefficient l1 norms of A,B, S bounds the retained polynomial
norm, and Tx,Tu bound its square's discarded spatial and parameter terms,

    a_next = Tx + (2*S+a+b)*a
    b_next = Tu + (2*S+a+b)*b.

This split follows from R^2=x^(m+1)*A*R+u^(p+1)*B*R. For p=0 the omitted d
forcing adds h to b at initialization and each subsequent iteration. Every
occurrence of d is the SAME complex variable. Bounds are for a whole parameter
disk, not independent parameter choices at each iteration. The resulting
pointwise remainder bound is a*|x|^(m+1)+b*|u|^(p+1).

These are numerical interval enclosures of an exact-real polynomial model,
not a Lean proof or a verified IEEE/GPU renderer. The timed binary64 fast path
has no proven floating-point error budget. Independent high precision point
checks are empirical validation; no final escape/color acceptance is claimed.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import platform
import statistics
import time

import mpmath
from mpmath import iv, mp
from mpmath.ctx_iv import ivmpc, ivmpf

from julia_return_acceleration import BASE, DIAMETER, Case, Coefficient, make_block

ROOT = Path(__file__).resolve().parents[2]
RADIUS = math.nextafter(DIAMETER * 5 / 8, math.inf)
STEPS = 39
DIGITS = 100


def upper(value: ivmpf) -> float:
    return math.nextafter(float(value.b), math.inf)


def enclose_coefficient(value: ivmpc) -> Coefficient:
    center = complex(float(value.real.mid), float(value.imag.mid))
    error = upper(abs(value - iv.mpc(center.real, center.imag)))
    return Coefficient(center.real, center.imag, error)


@dataclass(frozen=True)
class Norms:
    retained: list[ivmpf]
    spatial_tail: list[ivmpf]
    parameter_tail: list[ivmpf]


@dataclass(frozen=True)
class Series:
    degree: int
    parameter_order: int
    coefficients: list[list[ivmpc]]
    stored_coefficients: list[list[Coefficient]]
    steps: list[Norms]
    final_norms: list[ivmpf]
    construction_seconds: float


@dataclass(frozen=True)
class Disk:
    parameter_radius: float
    spatial_residual_upper: float
    parameter_residual_upper: float
    residual_upper: float
    stored_series_coefficient_error_upper: float
    stored_series_total_error_upper: float
    intermediate_modulus_upper: float
    certification_seconds: float


@dataclass(frozen=True)
class DegreeCase:
    degree: int
    parameter_order: int
    construction_seconds: float
    disks: list[Disk]


@dataclass(frozen=True)
class Budget:
    degree: int
    parameter_order: int
    truncation_error_target: float
    certified_parameter_radius: float | None
    residual_at_certified_radius: float
    first_uncertified_radius: float | None
    residual_at_first_uncertified_radius: float | None
    binary64_real_ulps_at_base: float | None
    binary64_imag_ulps_at_base: float | None


@dataclass(frozen=True)
class Prepared:
    coefficients: list[Coefficient]
    parameter_disk_fraction_upper: float
    residual_upper: float
    coefficient_error_upper: float
    total_endpoint_error_upper: float


@dataclass(frozen=True)
class Timing:
    series_construction_seconds: float
    disk_certification_seconds: float
    outward_membership_seconds_per_frame: float
    outward_preparation_seconds_per_frame: float
    binary64_preparation_seconds_per_frame: float
    fresh_interval_rebuild_median_seconds_per_frame: float
    fresh_interval_rebuild_total_seconds: float
    reused_interval_preparation_total_seconds_including_setup: float
    preparation_speedup_for_this_sequence: float
    estimated_break_even_frames: int
    coefficient_preparation_complex_multiplications: int
    retained_polynomial_complex_multiplications_per_point: int
    direct_quadratic_squarings_per_point: int


@dataclass(frozen=True)
class PointChecks:
    frames: int
    unique_binary64_parameters: int
    spatial_points_per_frame: int
    comparisons: int
    oracle_digits: list[int]
    maximum_oracle_precision_difference: float
    maximum_exact_evaluation_error_of_interval_prepared_polynomial: float
    maximum_exact_evaluation_error_of_fresh_polynomial: float
    maximum_binary64_reuse_evaluation_error: float
    maximum_binary64_direct_evaluation_error: float
    maximum_observed_error_over_interval_bound: float
    interval_bound_violations: int
    minimum_frame_total_endpoint_error_upper: float
    maximum_frame_total_endpoint_error_upper: float
    maximum_frame_coefficient_error_upper: float
    maximum_parameter_disk_fraction: float
    maximum_normalized_C_change: float
    maximum_relative_quadratic_scale_change: float
    outside_disk_parameter_rejected: bool


@dataclass(frozen=True)
class SequenceReport:
    degree: int
    parameter_order: int
    disk: Disk
    parameter_path: str
    timing: Timing
    point_checks: PointChecks


def norms_by_parameter(coefficients: list[list[ivmpc]]) -> list[ivmpf]:
    return [sum((abs(row[k]) for row in coefficients), iv.mpf(0))
            for k in range(len(coefficients[0]))]


def make_series(degree: int, parameter_order: int) -> Series:
    """Coefficients use raw delta, so the same series certifies many h values."""
    start = time.perf_counter()
    iv.dps = DIGITS
    m, p = degree // 2, parameter_order
    c, r = iv.mpc(BASE.real, BASE.imag), iv.mpf(RADIUS)
    coefficients = [[iv.mpc(0) for _ in range(p + 1)] for _ in range(m + 1)]
    coefficients[0][0], coefficients[1][0] = c, iv.mpc(r * r)
    if p:
        coefficients[0][1] = iv.mpc(1)
    steps: list[Norms] = []
    for _ in range(1, STEPS):
        retained = norms_by_parameter(coefficients)
        square = [[iv.mpc(0) for _ in range(2 * p + 1)] for _ in range(2 * m + 1)]
        nonzero = [(j, k, value) for j, row in enumerate(coefficients)
                   for k, value in enumerate(row) if value != 0]
        for a, (j, k, value) in enumerate(nonzero):
            for b in range(a, len(nonzero)):
                jj, kk, second = nonzero[b]
                product = value * second
                square[j + jj][k + kk] += product if a == b else 2 * product
        spatial_tail = [sum((abs(square[j][k]) for j in range(m + 1, 2 * m + 1)),
                            iv.mpf(0)) for k in range(2 * p + 1)]
        parameter_tail = [sum((abs(square[j][k]) for j in range(m + 1)), iv.mpf(0))
                          if k > p else iv.mpf(0) for k in range(2 * p + 1)]
        steps.append(Norms(retained, spatial_tail, parameter_tail))
        coefficients = [row[:p + 1] for row in square[:m + 1]]
        coefficients[0][0] += c
        if p:
            coefficients[0][1] += 1
    stored = [[enclose_coefficient(value) for value in row] for row in coefficients]
    return Series(degree, p, coefficients, stored, steps,
                  norms_by_parameter(coefficients), time.perf_counter() - start)


def weighted_norm(coefficients: list[ivmpf], radius: ivmpf) -> ivmpf:
    result = iv.mpf(0)
    for coefficient in reversed(coefficients):
        result = result * radius + coefficient
    return result


def certify(series: Series, radius: float) -> Disk:
    start = time.perf_counter()
    h = iv.mpf(radius)
    a, b = iv.mpf(0), h if series.parameter_order == 0 else iv.mpf(0)
    intermediate = RADIUS
    for step in series.steps:
        size = weighted_norm(step.retained, h)
        intermediate = max(intermediate, upper(size + a + b))
        factor = 2 * size + a + b
        a_next = weighted_norm(step.spatial_tail, h) + factor * a
        b_next = weighted_norm(step.parameter_tail, h) + factor * b
        if series.parameter_order == 0:
            b_next += h
        a, b = a_next, b_next
    intermediate = max(intermediate, upper(weighted_norm(series.final_norms, h) + a + b))
    coefficient_error = [sum((iv.mpf(row[k].error) for row in series.stored_coefficients),
                             iv.mpf(0)) for k in range(series.parameter_order + 1)]
    representation_error = weighted_norm(coefficient_error, h)
    return Disk(radius, upper(a), upper(b), upper(a + b), upper(representation_error),
                upper(a + b + representation_error), intermediate,
                time.perf_counter() - start)


def budget(series: Series, target: float) -> Budget:
    at_zero = certify(series, 0).residual_upper
    if at_zero > target:
        return Budget(series.degree, series.parameter_order, target, None, at_zero,
                      None, None, None, None)
    # Broad fixed brackets cover only this fixture; no claim of maximal validity
    # or failure of the underlying polynomial beyond the sufficient bound.
    low, high = 1e-18, 1e-4
    for _ in range(32):
        middle = math.sqrt(low * high)
        if certify(series, middle).residual_upper <= target:
            low = middle
        else:
            high = middle
    valid, invalid = certify(series, low), certify(series, high)
    return Budget(series.degree, series.parameter_order, target, low,
                  valid.residual_upper, high, invalid.residual_upper,
                  low / math.ulp(BASE.real), low / math.ulp(BASE.imag))


def delta_interval(c: complex) -> ivmpc:
    # Both inputs are exact binary64 values interpreted as real numbers.
    return iv.mpc(c.real, c.imag) - iv.mpc(BASE.real, BASE.imag)


def membership(c: complex, disk: Disk) -> ivmpf:
    fraction = abs(delta_interval(c)) / iv.mpf(disk.parameter_radius)
    if not fraction.b <= 1:
        raise ValueError("Parameter outside certified disk; recenter/rebuild required")
    return fraction


def prepare_interval(series: Series, disk: Disk, c: complex) -> Prepared:
    fraction = membership(c, disk)
    delta = delta_interval(c)
    coefficients: list[Coefficient] = []
    for row in series.coefficients:
        value = row[-1]
        for coefficient in reversed(row[:-1]):
            value = value * delta + coefficient
        coefficients.append(enclose_coefficient(value))
    remainder = (iv.mpf(disk.spatial_residual_upper)
                 + iv.mpf(disk.parameter_residual_upper) * fraction ** (series.parameter_order + 1))
    coefficient_error = sum((iv.mpf(value.error) for value in coefficients), iv.mpf(0))
    return Prepared(coefficients, upper(fraction), upper(remainder),
                    upper(coefficient_error), upper(remainder + coefficient_error))


def prepare_binary64(series: Series, disk: Disk, c: complex) -> list[complex]:
    """Timed fast candidate; membership and arithmetic are not IEEE-certified."""
    delta = c - BASE
    if abs(delta) > disk.parameter_radius:
        raise ValueError("Parameter outside candidate reuse disk")
    coefficients: list[complex] = []
    for row in series.stored_coefficients:
        value = complex(row[-1].real, row[-1].imag)
        for coefficient in reversed(row[:-1]):
            value = value * delta + complex(coefficient.real, coefficient.imag)
        coefficients.append(value)
    return coefficients


def evaluate_binary64(coefficients: list[complex], z: complex) -> complex:
    x = (z / RADIUS) ** 2
    value = coefficients[-1]
    for coefficient in reversed(coefficients[:-1]):
        value = value * x + coefficient
    return value


def direct_binary64(c: complex, z: complex) -> complex:
    for _ in range(STEPS):
        z = z * z + c
    return z


def evaluate_mp(coefficients: list[Coefficient], z: complex) -> mp.mpc:
    x = (mp.mpc(z.real, z.imag) / mp.mpf(RADIUS)) ** 2
    value = mp.mpc(coefficients[-1].real, coefficients[-1].imag)
    for coefficient in reversed(coefficients[:-1]):
        value = value * x + mp.mpc(coefficient.real, coefficient.imag)
    return value


def direct_mp(c: complex, z: complex) -> mp.mpc:
    value, parameter = mp.mpc(z.real, z.imag), mp.mpc(c.real, c.imag)
    for _ in range(STEPS):
        value = value * value + parameter
    return value


def geometry(c: complex) -> tuple[mp.mpc, mp.mpc, mp.mpc, mp.mpc]:
    a, b, da, db = mp.mpc(c.real, c.imag), mp.mpc(1), mp.mpc(1), mp.mpc(0)
    parameter = mp.mpc(c.real, c.imag)
    for _ in range(1, STEPS):
        a, b, da, db = a * a + parameter, 2 * a * b, 2 * a * da + 1, 2 * (da * b + a * db)
    return a * b, b, da * b + a * db, db / b


def spatial_samples() -> list[complex]:
    values = [0j, complex(RADIUS), complex(-RADIUS), 1j * RADIUS, -1j * RADIUS]
    for fraction in (0.25, 0.6, 0.99):
        for k in range(12):
            angle = 2 * math.pi * k / 12
            values.append(RADIUS * fraction * complex(math.cos(angle), math.sin(angle)))
    return values


def moving_parameters(radius: float, frames: int) -> list[complex]:
    # The maximum ideal path norm is 0.9375 h. The interval guard checks the
    # actual rounded binary64 parameters, including the closing frame.
    return [BASE + radius * complex(0.9 * math.sin(2 * math.pi * i / (frames - 1)),
                                   0.6 * math.sin(4 * math.pi * i / (frames - 1)))
            for i in range(frames)]


def sequence_report(series: Series, radius: float, frames: int) -> SequenceReport:
    disk = certify(series, radius)
    parameters = moving_parameters(radius, frames)
    prepared = [prepare_interval(series, disk, c) for c in parameters]
    fast = [prepare_binary64(series, disk, c) for c in parameters]

    member_times, preparation_times, fast_times = [], [], []
    for _ in range(3):
        start = time.perf_counter()
        for _ in range(10):
            for c in parameters:
                membership(c, disk)
        member_times.append((time.perf_counter() - start) / (10 * frames))
        start = time.perf_counter()
        for c in parameters:
            prepare_interval(series, disk, c)
        preparation_times.append((time.perf_counter() - start) / frames)
        start = time.perf_counter()
        for _ in range(100):
            for c in parameters:
                prepare_binary64(series, disk, c)
        fast_times.append((time.perf_counter() - start) / (100 * frames))

    fresh = [make_block(Case("moving-c", c.real, c.imag, DIAMETER, STEPS), series.degree)
             for c in parameters]
    rebuild_median = statistics.median(block.construction_seconds for block in fresh)
    rebuild_total = sum(block.construction_seconds for block in fresh)
    preparation_median = statistics.median(preparation_times)
    reused_total = series.construction_seconds + disk.certification_seconds + frames * preparation_median
    points = spatial_samples()
    max_oracle_difference = max_reuse = max_fresh = max_fast = max_direct = max_ratio = 0.0
    max_C_change = max_b_change = 0.0
    violations = 0
    with mp.workdps(160):
        base_C, base_b, _, _ = geometry(BASE)
        for frame, c in enumerate(parameters):
            actual_C, actual_b, _, _ = geometry(c)
            max_C_change = max(max_C_change, float(abs(actual_C - base_C)))
            max_b_change = max(max_b_change, float(abs(actual_b / base_b - 1)))
            for z in points:
                with mp.workdps(100):
                    lower_precision = direct_mp(c, z)
                oracle = direct_mp(c, z)
                max_oracle_difference = max(max_oracle_difference, float(abs(oracle - lower_precision)))
                reuse_error = abs(oracle - evaluate_mp(prepared[frame].coefficients, z))
                fresh_error = abs(oracle - evaluate_mp(fresh[frame].coefficients, z))
                fast_value = evaluate_binary64(fast[frame], z)
                direct_value = direct_binary64(c, z)
                max_reuse = max(max_reuse, float(reuse_error))
                max_fresh = max(max_fresh, float(fresh_error))
                max_fast = max(max_fast, float(abs(oracle - mp.mpc(fast_value.real, fast_value.imag))))
                max_direct = max(max_direct, float(abs(oracle - mp.mpc(direct_value.real, direct_value.imag))))
                bound = mp.mpf(prepared[frame].total_endpoint_error_upper)
                max_ratio = max(max_ratio, float(reuse_error / bound))
                violations += int(reuse_error > bound)
    outside_rejected = False
    try:
        prepare_interval(series, disk, BASE + 2 * radius)
    except ValueError:
        outside_rejected = True
    if violations or not outside_rejected:
        raise AssertionError("Parameter reuse enclosure or disk rejection failed")
    timing = Timing(
        series.construction_seconds, disk.certification_seconds,
        statistics.median(member_times), preparation_median, statistics.median(fast_times),
        rebuild_median, rebuild_total, reused_total, rebuild_total / reused_total,
        math.ceil((series.construction_seconds + disk.certification_seconds)
                  / (rebuild_median - preparation_median)),
        (series.degree // 2 + 1) * series.parameter_order, series.degree // 2, STEPS,
    )
    checks = PointChecks(
        frames, len(set(parameters)), len(points), frames * len(points), [100, 160],
        max_oracle_difference, max_reuse, max_fresh, max_fast, max_direct, max_ratio, violations,
        min(frame.total_endpoint_error_upper for frame in prepared),
        max(frame.total_endpoint_error_upper for frame in prepared),
        max(frame.coefficient_error_upper for frame in prepared),
        max(frame.parameter_disk_fraction_upper for frame in prepared), max_C_change, max_b_change,
        outside_rejected,
    )
    return SequenceReport(series.degree, series.parameter_order, disk,
                          "c_i = binary64(c0 + h*(0.9*sin(t_i) + 0.6i*sin(2*t_i))); "
                          "t_i=2*pi*i/(frames-1); c fixed within each orbit", timing, checks)


def stale_bound(series: Series, radius: float) -> float:
    """A tighter sufficient bound for keeping the old p=0 polynomial unchanged.

    The richer series is used only to bound its omitted parameter terms; the
    candidate renderer still evaluates the old degree-16 polynomial at c0.
    """
    disk = certify(series, radius)
    norms = norms_by_parameter(series.coefficients)
    norms[0] = iv.mpf(0)
    old_representation_error = sum((iv.mpf(row[0].error) for row in series.stored_coefficients),
                                   iv.mpf(0))
    return upper(weighted_norm(norms, iv.mpf(radius)) + iv.mpf(disk.residual_upper)
                 + old_representation_error)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "formal/checks/julia-parameter-reuse-results.json")
    parser.add_argument("--frames", type=int, default=33)
    args = parser.parse_args()
    if args.frames < 3:
        parser.error("--frames must be at least 3")
    iv.dps = DIGITS
    series = {(16, p): make_series(16, p) for p in range(4)}
    series[(12, 2)], series[(20, 2)] = make_series(12, 2), make_series(20, 2)
    degree_cases = [DegreeCase(degree, p, value.construction_seconds,
                              [certify(value, h) for h in (1e-12, 1e-10, 1e-8, 1e-7, 1e-6)])
                    for (degree, p), value in series.items()]
    budgets = [budget(value, 1e-12) for value in series.values()]
    sequences = [sequence_report(series[(16, p)], h, args.frames)
                 for p, h in ((1, 1e-10), (2, 1e-8), (3, 1e-7))]
    with mp.workdps(100):
        C, b, dC, db_over_b = geometry(BASE)
        base_geometry = {
            "normalized_C_real": float(C.real), "normalized_C_imag": float(C.imag),
            "quadratic_coefficient_abs": float(abs(b)),
            "normalized_C_parameter_derivative_abs": float(abs(dC)),
            "quadratic_log_derivative_abs": float(abs(db_over_b)),
        }
    stale = [{"parameter_radius": h,
              "unchanged_polynomial_residual_upper_using_shared_parameter_series":
                  stale_bound(series[(16, 3)], h)} for h in (1e-16, 1e-15, 1e-12, 1e-10)]
    stale_low, stale_high = 1e-18, 1e-10
    for _ in range(32):
        stale_middle = math.sqrt(stale_low * stale_high)
        if stale_bound(series[(16, 3)], stale_middle) <= 1e-12:
            stale_low = stale_middle
        else:
            stale_high = stale_middle
    output = {
        "schema_version": 1,
        "purpose": "#310 fixed-return preparation reuse while c changes between frames",
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "mpmath": mpmath.__version__, "interval_decimal_digits": DIGITS},
        "fixture": {"c_real_binary64": BASE.real, "c_imag_binary64": BASE.imag,
                    "diameter_binary64": DIAMETER, "physical_disk_radius_binary64": RADIUS,
                    "return_count": STEPS, "base_geometry": base_geometry},
        "scope": [
            "Each c and initial z are exact real interpretations of their binary64 inputs.",
            "c is constant through every orbit; only the frame-to-frame parameter changes.",
            "Physical radius and return count are fixed; no moving root or camera normalization is used.",
            "Uniform analytic remainders and coefficient enclosures use 100-digit outward mpmath.iv arithmetic.",
            "The 1e-12 budget bounds one-block truncation only, not final escape color or long-orbit error.",
            "Interval-prepared coefficient errors bound exact evaluation of the represented polynomial.",
            "Binary64 preparation/evaluation timings and point errors are empirical, not IEEE certificates.",
            "Timings measure Python wall time for preparation only, not end-to-end rendering throughput.",
            "Synthetic trajectories do not estimate real audio parameter residence time or reuse hit rate.",
            "No GPU timings, production shader integration, or proof of Julia topology for the parameter disk.",
        ],
        "degree_and_parameter_order_cases": [asdict(case) for case in degree_cases],
        "sufficient_truncation_budgets": [asdict(value) for value in budgets],
        "unchanged_polynomial_bounds": stale,
        "unchanged_polynomial_tighter_budget": {
            "method": "Use p=3 interval series to bound parameter variation while evaluating only old p=0 map",
            "total_exact_evaluation_error_target_including_stored_coefficients": 1e-12,
            "certified_parameter_radius": stale_low,
            "total_error_upper": stale_bound(series[(16, 3)], stale_low),
            "first_uncertified_radius": stale_high,
            "binary64_real_ulps_at_base": stale_low / math.ulp(BASE.real),
            "binary64_imag_ulps_at_base": stale_low / math.ulp(BASE.imag),
        },
        "moving_parameter_sequences": [asdict(sequence) for sequence in sequences],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
    for sequence in sequences:
        print(f"p={sequence.parameter_order}, h={sequence.disk.parameter_radius:.1e}: "
              f"bound={sequence.disk.residual_upper:.4g}, "
              f"prepare={1e3*sequence.timing.outward_preparation_seconds_per_frame:.3f} ms/frame, "
              f"break-even={sequence.timing.estimated_break_even_frames} frames, "
              f"violations={sequence.point_checks.interval_bound_violations}")


if __name__ == "__main__":
    main()
