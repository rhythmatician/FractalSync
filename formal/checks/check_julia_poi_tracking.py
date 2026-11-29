#!/usr/bin/env python3
"""Reproduce numerical POI diagnostics for the authored Lateralus rehearsal.

Run from the repository root:
    .venv/bin/python formal/checks/check_julia_poi_tracking.py
    .venv/bin/python formal/checks/check_julia_poi_tracking.py --output results.json

These are 80-digit numerical checks of an analytic model, outside the Lean
audit and the runtime/training import graph. Disk samples are not a proof over
the whole disk. No image-feature correspondence, GPU arithmetic, or visible
morphology is certified here. The accompanying Lean modules provide their own
exact-arithmetic certificates independently of this script.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from itertools import combinations
import json
from pathlib import Path

import mpmath
from mpmath import mp, mpc, mpf


@dataclass(frozen=True)
class ComplexNumber:
    real: str
    imag: str


@dataclass(frozen=True)
class Anchor:
    parameter: ComplexNumber
    period_two_point: ComplexNumber
    partner_point: ComplexNumber
    polynomial_residual: str
    point_derivative: ComplexNumber
    point_derivative_norm: str
    denominator_norm: str
    return_multiplier: ComplexNumber
    return_multiplier_norm: str


@dataclass(frozen=True)
class AuthoredPoint:
    name: str
    position: ComplexNumber
    distance_to_period_two_point: str
    period_two_polynomial_residual: str
    second_iterate_return_residual: str
    fixed_point_residual: str


@dataclass(frozen=True)
class StepSample:
    parameter_step_norm: str
    stale_point_error: str
    first_order_predictor_error: str
    central_derivative_error: str
    secant_gain: str
    predictor_error_over_step_squared: str


@dataclass(frozen=True)
class DirectionSamples:
    name: str
    unit_direction: ComplexNumber
    samples: list[StepSample]
    successive_stale_error_ratios: list[str]
    successive_predictor_error_ratios: list[str]
    successive_central_derivative_error_ratios: list[str]


@dataclass(frozen=True)
class FiniteRegion:
    status: str
    parameter_radius: str
    rational_point_center: ComplexNumber
    point_radius: str
    proposed_uniform_gain: str
    center_polynomial_residual: str
    center_error_against_analytic_root: str
    contraction_factor: str
    self_map_budget_margin: str
    uniform_denominator_lower_estimate: str
    uniform_gain_upper_estimate: str
    sampled_parameter_count: int
    sampled_secant_pair_count: int
    maximum_sampled_point_distance_to_center: str
    maximum_sampled_derivative_norm: str
    maximum_sampled_secant_gain: str


@dataclass(frozen=True)
class StaleCameraRow:
    zoom: str
    pixels_per_complex_unit: str
    parameter_speed_limit_per_second: str
    parameter_step_limit: str
    point_error_budget: str
    resulting_pixel_error_bound: str


@dataclass(frozen=True)
class Report:
    status: str
    mpmath_version: str
    working_decimal_digits: int
    displayed_significant_digits: int
    sources: list[str]
    anchor: Anchor
    authored_points: list[AuthoredPoint]
    finite_differences: list[DirectionSamples]
    finite_region: FiniteRegion
    stale_camera_assumptions: list[str]
    stale_camera_table: list[StaleCameraRow]


def number(value: mpf) -> str:
    return mp.nstr(value, 40)


def complex_number(value: mpc) -> ComplexNumber:
    return ComplexNumber(number(value.real), number(value.imag))


def period_two_point(parameter: mpc) -> mpc:
    """The local principal-square-root branch at the rehearsal parameter."""
    return -(1 + mp.sqrt(-3 - 4 * parameter)) / 2


def polynomial_residual(parameter: mpc, point: mpc) -> mpc:
    return point * point + point + parameter + 1


def quadratic(parameter: mpc, point: mpc) -> mpc:
    return point * point + parameter


def check_direction(parameter: mpc, point: mpc, derivative: mpc,
                    name: str, direction: mpc) -> DirectionSamples:
    assert abs(abs(direction) - 1) < mp.mpf("1e-70")
    steps = tuple(map(mp.mpf, ("0.0005", "0.00005", "0.000005", "0.0000005", "0.00000005")))
    stale_errors: list[mpf] = []
    predictor_errors: list[mpf] = []
    derivative_errors: list[mpf] = []
    samples: list[StepSample] = []
    for step in steps:
        delta = direction * step
        forward = period_two_point(parameter + delta)
        backward = period_two_point(parameter - delta)
        displacement = forward - point
        predictor_remainder = displacement - derivative * delta
        central_derivative = (forward - backward) / (2 * delta)
        stale = abs(displacement)
        predictor = abs(predictor_remainder)
        central_error = abs(central_derivative - derivative)
        # This independent polynomial identity checks the derivative sign and
        # the exact quadratic predictor remainder at the selected branch.
        assert abs(predictor_remainder + displacement**2 / (2 * point + 1)) < mp.mpf("1e-70")
        assert stale / step < mp.mpf("1.5")
        assert predictor / step**2 < mp.mpf(27) / 8
        stale_errors.append(stale)
        predictor_errors.append(predictor)
        derivative_errors.append(central_error)
        samples.append(StepSample(number(step), number(stale), number(predictor),
                                  number(central_error), number(stale / step),
                                  number(predictor / step**2)))

    stale_ratios = [a / b for a, b in zip(stale_errors, stale_errors[1:])]
    predictor_ratios = [a / b for a, b in zip(predictor_errors, predictor_errors[1:])]
    derivative_ratios = [a / b for a, b in zip(derivative_errors, derivative_errors[1:])]
    # Reducing the parameter step tenfold yields linear position error and
    # quadratic first-order-predictor / central-difference error.
    assert all(mp.mpf("9.8") < ratio < mp.mpf("10.2") for ratio in stale_ratios)
    assert all(mp.mpf(98) < ratio < mp.mpf(102) for ratio in predictor_ratios)
    assert all(mp.mpf(98) < ratio < mp.mpf(102) for ratio in derivative_ratios)
    return DirectionSamples(name, complex_number(direction), samples,
                            list(map(number, stale_ratios)), list(map(number, predictor_ratios)),
                            list(map(number, derivative_ratios)))


def check_region(parameter: mpc, point: mpc) -> FiniteRegion:
    center = mp.mpc("-0.7324979197513622", "0.2430129269991843")
    radius = mp.mpf("0.001")
    parameter_radius = mp.mpf("0.0005")
    gain = mp.mpf("1.5")
    denominator = abs(2 * center + 1)
    residual = abs(polynomial_residual(parameter, center))
    denominator_floor = denominator - 2 * radius
    self_map_margin = denominator * radius - (residual + parameter_radius + radius**2)
    # Numerical evaluation of the finite certificate's premises. The universal
    # theorem belongs to Lean, not to these floating-point comparisons.
    assert 2 * radius < denominator
    assert self_map_margin > 0
    assert 1 / denominator_floor < gain

    parameters = [parameter]
    for radial_index in range(1, 5):
        for angle_index in range(64):
            angle = 2 * mp.pi * angle_index / 64
            offset = parameter_radius * radial_index / 4 * mp.exp(mp.j * angle)
            parameters.append(parameter + offset)
    points = [period_two_point(c) for c in parameters]
    point_distances = [abs(p - center) for p in points]
    derivative_norms = [1 / abs(2 * p + 1) for p in points]
    assert max(point_distances) < radius
    assert max(derivative_norms) < gain
    assert all(abs(c - parameter) <= parameter_radius * (1 + mp.mpf("1e-70")) for c in parameters)
    assert all(abs(polynomial_residual(c, p)) < mp.mpf("1e-70")
               for c, p in zip(parameters, points))
    secants = [abs(points[j] - points[i]) / abs(parameters[j] - parameters[i])
               for i, j in combinations(range(len(parameters)), 2)]
    assert max(secants) < gain
    return FiniteRegion(
        "Numerical premise checks and finite samples; not a whole-disk proof.",
        number(parameter_radius), complex_number(center), number(radius), number(gain),
        number(residual), number(abs(center - point)), number(2 * radius / denominator),
        number(self_map_margin), number(denominator_floor), number(1 / denominator_floor),
        len(parameters), len(secants), number(max(point_distances)),
        number(max(derivative_norms)), number(max(secants)),
    )


def stale_camera_table() -> list[StaleCameraRow]:
    pixels, span, stale, gain, tolerance = map(mp.mpf, ("1080", "2.7", "1", "1.5", "1"))
    stale /= 60
    rows: list[StaleCameraRow] = []
    for zoom in map(mp.mpf, ("100", "1000", "13500", "1000000")):
        screen_scale = pixels * zoom / span
        velocity = tolerance / (screen_scale * gain * stale)
        point_error = gain * velocity * stale
        pixel_error = screen_scale * point_error
        assert abs(velocity - 1 / (10 * zoom)) < mp.mpf("1e-70")
        assert abs(pixel_error - tolerance) < mp.mpf("1e-70")
        rows.append(StaleCameraRow(number(zoom), number(screen_scale), number(velocity),
                                   number(velocity * stale), number(point_error), number(pixel_error)))
    return rows


def build_report() -> Report:
    parameter = mp.mpc("-0.745", "0.113")
    point = period_two_point(parameter)
    derivative = -1 / (2 * point + 1)
    multiplier = 4 * (parameter + 1)
    assert abs(polynomial_residual(parameter, point)) < mp.mpf("1e-70")
    assert abs(quadratic(parameter, quadratic(parameter, point)) - point) < mp.mpf("1e-70")
    assert abs(quadratic(parameter, point) - point) > mp.mpf("0.6")
    authored = (
        ("picked parent", mp.mpc("-0.73254", "0.24301")),
        ("small eye", mp.mpc("-0.73730", "0.23969")),
        ("nested eye", mp.mpc("-0.73695348", "0.23992303")),
    )
    authored_points = [
        AuthoredPoint(name, complex_number(position), number(abs(position - point)),
                      number(abs(polynomial_residual(parameter, position))),
                      number(abs(quadratic(parameter, quadratic(parameter, position)) - position)),
                      number(abs(quadratic(parameter, position) - position)))
        for name, position in authored
    ]
    directions = (("real", mp.mpc(1)), ("imaginary", mp.mpc(0, 1)),
                  ("northeast", mp.mpc(1, 1) / mp.sqrt(2)),
                  ("northwest", mp.mpc(-1, 2) / mp.sqrt(5)))
    return Report(
        "Numerical diagnostic only. Exact-real proofs, image correspondence, and GPU behavior are separate.",
        mpmath.__version__, mp.dps, 40,
        ["runtime-core/examples/rehearse_lateralus_full.rs", "shared/shaders/julia.frag",
         "formal/FractalSync/JuliaRootCertificate.lean", "formal/FractalSync/JuliaTracking.lean"],
        Anchor(complex_number(parameter), complex_number(point), complex_number(-1 - point),
               number(abs(polynomial_residual(parameter, point))), complex_number(derivative),
               number(abs(derivative)), number(abs(2 * point + 1)),
               complex_number(multiplier), number(abs(multiplier))),
        authored_points,
        [check_direction(parameter, point, derivative, name, direction) for name, direction in directions],
        check_region(parameter, point),
        ["1080 pixels along the minimum viewport dimension; complex-plane span 2.7/zoom.",
         "At most 1/60 second of staleness, uniform landmark gain K=1.5, one-pixel tolerance.",
         "The camera is centered exactly on the previous tracked point; localization and rounding error are zero in this example.",
         "The parameter and its continued root remain in the stated finite region throughout the stale interval.",
         "This is a sufficient sample-and-hold translation-error budget, not an intrinsic limit on an exactly tracking camera or a morphology guarantee."],
        stale_camera_table(),
    )


def main() -> None:
    if not __debug__:
        raise RuntimeError("Run without -O: these numerical diagnostics require assertions")
    if mpmath.__version__ != "1.3.0":
        raise RuntimeError("Reproduce with mpmath==1.3.0 from formal/checks/requirements.txt")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write deterministic JSON instead of printing it")
    args = parser.parse_args()
    mp.dps = 80
    content = json.dumps(asdict(build_report()), indent=2, ensure_ascii=False) + "\n"
    if args.output is None:
        print(content, end="")
    else:
        args.output.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
