#!/usr/bin/env python3
"""Reproduce the exact-decimal #310 coefficient and interval checks.

Optional research requirement: mpmath (checked with 1.3.0). No runtime/training
imports. Run from the repository root:

    python formal/checks/check_julia_critical_zoom.py

Calculations at 80 and 100 decimal digits agree within the stored 1e-30
scaled tolerance (absolute below unit magnitude, relative above). Independent mpmath.iv
interval computations enclose the whole-disk residual majorant at 80 digits
and the escaping critical orbit at 512 digits. These interval results trust
mpmath and Python; they are not Lean-certified numerical instances.

For F_n(z)=a_n+b_n*z^2+z^4*Q_n(z), the nonnegative recurrence below bounds
|Q_n(z)| on |z|<=r. Thus r^2*M_n/|b_n| bounds the entire residual relative to
the quadratic term on that disk. The separately reported quartic ratio only
measures d_n*z^4 and does not bound the higher terms. Neither result establishes
a polynomial-like restriction, Julia-set conjugacy, or a useful zoom for all c.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

from mpmath import iv, mp

C_REAL = "-0.743643887037151"
C_IMAG = "0.131825904205330"
WIDTH = "0.009860138819832269"
SIGNIFICANT_DIGITS = 35
TOLERANCE = "1e-30"


@dataclass(frozen=True)
class IntervalChecks:
    majorant_decimal_precision: int = 80
    escape_decimal_precision: int = 512
    disk_radius: str = "0.006162586762395168125"
    n39_relative_bound_lower: str = "0.03661257984797365084"
    n39_relative_bound_upper: str = "0.03661257984797365085"
    n39_relative_bound_less_than_0_04: bool = True
    n78_relative_bound_lower: str = "2.94386345538863284620"
    n78_relative_bound_upper: str = "2.94386345538863284621"
    critical_modulus_3084_lower: str = "1.51217127098468748837"
    critical_modulus_3084_upper: str = "1.51217127098468748838"
    critical_modulus_3085_lower: str = "2.99674121021896813694"
    critical_modulus_3085_upper: str = "2.99674121021896813695"
    parameter_modulus_less_than_2: bool = True
    all_critical_moduli_before_3085_less_than_2: bool = True
    first_critical_radius_2_crossing: int = 3085


@dataclass(frozen=True)
class NumericalChecks:
    estimate_decimal_precisions: tuple[int, int]
    printed_significant_digits: int
    scaled_tolerance: str
    comparison_rule: str
    point_estimates: dict[str, str]
    interval_checks: IntervalChecks


def require(condition: bool | None, message: str) -> None:
    if condition is not True:
        raise AssertionError(message)


def point_estimates(decimal_precision: int) -> dict[str, str]:
    results: dict[str, str] = {}
    with mp.workdps(decimal_precision):
        c = mp.mpc(C_REAL, C_IMAG)
        width = mp.mpf(WIDTH)
        horizontal_radius = width / 2
        # The 4:3 viewport corner lies exactly 5*width/8 from zero.
        disk_radius = width * 5 / 8
        a, b, d = c, mp.mpc(1), mp.mpc(0)
        majorant = mp.mpf(0)
        first_return = 0
        for n in range(1, 79):
            if not first_return and abs(a) < mp.mpf("0.2"):
                first_return = n
            if n in (39, 78):
                values = {
                    "a_real": a.real, "a_imag": a.imag,
                    "b_real": b.real, "b_imag": b.imag,
                    "d_real": d.real, "d_imag": d.imag,
                    "abs_a": abs(a), "abs_b": abs(b),
                    "inverse_abs_b": 1 / abs(b), "arg_b_radians": mp.arg(b),
                    "effective_c_real": (a * b).real,
                    "effective_c_imag": (a * b).imag,
                    "normalized_horizontal_width": width * abs(b),
                    "quartic_ratio_horizontal_radius": abs(d) * horizontal_radius**2 / abs(b),
                    "quartic_ratio_disk_radius": abs(d) * disk_radius**2 / abs(b),
                    "full_residual_majorant": majorant,
                    "full_residual_relative_bound": disk_radius**2 * majorant / abs(b),
                }
                for name, value in values.items():
                    results[f"n{n}.{name}"] = mp.nstr(value, SIGNIFICANT_DIGITS)
            majorant = (
                abs(b)**2 + 2 * abs(a) * majorant
                + 2 * abs(b) * disk_radius**2 * majorant
                + disk_radius**4 * majorant**2
            )
            a, b, d = a * a + c, 2 * a * b, b * b + 2 * a * d
        results["first_return_abs_a_below_0_2"] = str(first_return)
        z = mp.mpc(0)
        first_escape = 0
        for n in range(1, 3088):
            z = z * z + c
            if not first_escape and abs(z) > 2:
                first_escape = n
            if n >= 3084:
                results[f"critical_modulus_{n}"] = mp.nstr(abs(z), SIGNIFICANT_DIGITS)
        results["first_critical_radius_2_crossing"] = str(first_escape)
    return results


def interval_checks() -> IntervalChecks:
    result = IntervalChecks()
    iv.dps = result.majorant_decimal_precision
    c = iv.mpc(C_REAL, C_IMAG)
    r = iv.mpf(WIDTH) * 5 / 8
    a, b = c, iv.mpc(1)
    majorant = iv.mpf(0)
    for n in range(1, 79):
        if n in (39, 78):
            ratio = r**2 * majorant / abs(b)
            lower = result.n39_relative_bound_lower if n == 39 else result.n78_relative_bound_lower
            upper = result.n39_relative_bound_upper if n == 39 else result.n78_relative_bound_upper
            require(ratio > iv.mpf(lower), f"n={n}: lower majorant enclosure")
            require(ratio < iv.mpf(upper), f"n={n}: upper majorant enclosure")
            if n == 39:
                require(ratio < iv.mpf("0.04"), "n=39: whole residual bound must be <4%")
        majorant = (
            abs(b)**2 + 2 * abs(a) * majorant
            + 2 * abs(b) * r**2 * majorant + r**4 * majorant**2
        )
        a, b = a * a + c, 2 * a * b

    # Rectangular intervals at 80 digits grow too wide during 3,085 iterates.
    # A separate 512-digit run keeps the enclosure informative to escape.
    iv.dps = result.escape_decimal_precision
    c = iv.mpc(C_REAL, C_IMAG)
    require(abs(c) < 2, "parameter must satisfy the radius-2 escape criterion")
    z = iv.mpc(0)
    for n in range(1, 3086):
        z = z * z + c
        modulus = abs(z)
        if n < 3085:
            require(modulus < 2, f"critical orbit before first crossing: n={n}")
        else:
            require(modulus > 2, "critical orbit must escape at n=3085")
        if n == 3084:
            require(modulus > iv.mpf(result.critical_modulus_3084_lower), "3084 lower enclosure")
            require(modulus < iv.mpf(result.critical_modulus_3084_upper), "3084 upper enclosure")
        if n == 3085:
            require(modulus > iv.mpf(result.critical_modulus_3085_lower), "3085 lower enclosure")
            require(modulus < iv.mpf(result.critical_modulus_3085_upper), "3085 upper enclosure")
    return result


def compare_values(actual: dict[str, str], expected: dict[str, str], context: str) -> None:
    require(actual.keys() == expected.keys(), f"{context}: numeric fields differ")
    with mp.workdps(100):
        for name, value in actual.items():
            a, b = mp.mpf(value), mp.mpf(expected[name])
            require(abs(a - b) <= mp.mpf(TOLERANCE) * max(1, abs(b)), f"{context}: {name}")


def compute_checks() -> NumericalChecks:
    low = point_estimates(80)
    high = point_estimates(100)
    compare_values(low, high, "80 versus 100 decimal digits")
    return NumericalChecks(
        (80, 100), SIGNIFICANT_DIGITS, TOLERANCE,
        "abs(actual-expected) <= tolerance*max(1,abs(expected))", high, interval_checks(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path,
                        default=Path(__file__).with_name("julia-critical-zoom-fixture.json"))
    parser.add_argument("--output", type=Path, help="Write the checked numerical report as JSON.")
    args = parser.parse_args()
    report = compute_checks()
    fixture = json.loads(args.fixture.read_text(encoding="utf-8"))["numerical_checks"]
    expected: dict[str, str] = fixture["point_estimates"]
    compare_values(report.point_estimates, expected, "committed fixture")
    require(asdict(report.interval_checks) == fixture["interval_checks"], "committed interval checks")
    text = json.dumps(asdict(report), indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    print("PASS: decimal estimates, committed fixture, full-disk interval bound, and critical escape.")
    print("Interval evidence uses mpmath.iv; these numerical instances are not checked by Lean.")


if __name__ == "__main__":
    main()
