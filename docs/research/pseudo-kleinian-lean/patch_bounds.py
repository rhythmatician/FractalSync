"""Exact-rational enclosures for the reference regular inverse-branch ball.

The scalar and geometric formulas correspond to the Lean research modules.
Python integer/Fraction checks are separate evidence, not a Lean-checked
numerical instantiation or a certificate for compiled floating-point evaluation.
No runtime or training code imports this offline diagnostic.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
import json
from math import isqrt
from pathlib import Path
from typing import TypedDict


class EnclosureRecord(TypedDict):
    lower_rational: str
    upper_rational: str
    lower_display: float
    upper_display: float


@dataclass(frozen=True)
class Interval:
    """Closed rational interval; every operation rounds outwards exactly."""

    lo: Fraction
    hi: Fraction

    def __post_init__(self) -> None:
        if self.lo > self.hi:
            raise ValueError("Reversed interval")

    @staticmethod
    def scalar(value: str) -> Interval:
        q = Fraction(value)
        return Interval(q, q)

    def add(self, other: Interval) -> Interval:
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def sub(self, other: Interval) -> Interval:
        return Interval(self.lo - other.hi, self.hi - other.lo)

    def mul(self, other: Interval) -> Interval:
        values = [self.lo * other.lo, self.lo * other.hi,
                  self.hi * other.lo, self.hi * other.hi]
        return Interval(min(values), max(values))

    def div(self, other: Interval) -> Interval:
        if other.lo <= 0 <= other.hi:
            raise ValueError("Division interval contains zero")
        return self.mul(Interval(1 / other.hi, 1 / other.lo))

    def absolute(self) -> Interval:
        if self.lo >= 0:
            return self
        if self.hi <= 0:
            return Interval(-self.hi, -self.lo)
        return Interval(Fraction(0), max(-self.lo, self.hi))

    def sqrt(self, digits: int = 30) -> Interval:
        if self.lo < 0:
            raise ValueError("Negative square-root interval")
        scale = 10 ** digits
        lower = Fraction(isqrt(self.lo.numerator * scale * scale // self.lo.denominator), scale)
        upper = Fraction(isqrt(self.hi.numerator * scale * scale // self.hi.denominator) + 1, scale)
        assert lower * lower <= self.lo and self.hi <= upper * upper
        return Interval(lower, upper)

    def record(self) -> EnclosureRecord:
        return {"lower_rational": str(self.lo), "upper_rational": str(self.hi),
                "lower_display": float(self.lo), "upper_display": float(self.hi)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parent / "evidence" / "patch_bounds.json")
    args = parser.parse_args()

    # Exact decimal parameters of BASE in visible_recursion.py, recorded explicitly.
    size = Fraction("1.06348")
    widths = [Fraction(s) for s in ["1.0084", "1", "1.0084"]]
    constant = [Fraction(s) for s in ["1.97016", "-0.03052", "-0.1194"]]
    a = constant[1] ** 2 + constant[2] ** 2
    b = (2 * widths[0] - constant[0]) ** 2
    threshold = max(Fraction(1), 1 - constant[0] / widths[0],
                    1 + abs(constant[1]) / widths[1], 1 + abs(constant[2]) / widths[2])

    def h(k: Fraction) -> Fraction:
        return a * k / (k - 1) ** 2 + b * k / (k + 1) ** 2

    lower, upper = Fraction("1.12"), Fraction("1.14")
    assert threshold < lower and h(lower) > size > h(upper)
    for _ in range(90):
        middle = (lower + upper) / 2
        if h(middle) > size:
            lower = middle
        else:
            upper = middle
    assert h(lower) > size >= h(upper) and threshold < lower
    k = Interval(lower, upper)
    one, two = Interval.scalar("1"), Interval.scalar("2")
    size_i = Interval(size, size)
    width_i = [Interval(w, w) for w in widths]
    c_i = [Interval(c, c) for c in constant]
    point = [k.mul(two.mul(width_i[0])).add(c_i[0]).div(one.add(k)),
             c_i[1].div(one.sub(k)), c_i[2].div(one.sub(k))]
    fold_margins = [point[0].sub(width_i[0]), width_i[1].sub(point[1].absolute()),
                    width_i[2].sub(point[2].absolute())]
    radius = Interval.scalar("0.04")
    inversion_radius = size_i.sqrt()
    center_distance = size_i.mul(k).sqrt()  # ||p-C||² = K*k at the fixed point.
    folded_radius = size_i.div(k).sqrt()     # ||Qp+t||² = K/k.
    denominator = center_distance.sub(radius)
    radial_factor = size_i.div(center_distance.mul(denominator))
    pairwise_factor = size_i.div(denominator.mul(denominator))
    active_margin = inversion_radius.sub(folded_radius.add(radius))
    center_margin = folded_radius.sub(radius)
    maximum_component = max(x.absolute().hi for x in point) + radius.hi

    checks = {
        "root_above_strict_branch_threshold": threshold < k.lo,
        "all_fold_margins_exceed_ball_radius": all(m.lo > radius.hi for m in fold_margins),
        "ball_avoids_inverse_center": denominator.lo > 0,
        "inverse_radial_factor_below_0_922": radial_factor.hi < Fraction("0.922"),
        "inverse_pairwise_factor_below_0_956": pairwise_factor.hi < Fraction("0.956"),
        "positive_active_inversion_margin": active_margin.lo > 0,
        "ball_avoids_folded_center": center_margin.lo > 0,
        "folded_radius_above_shader_floor": center_margin.lo ** 2 > Fraction("1e-30"),
        "ball_inside_outer_bailout_threshold": maximum_component < 60,
    }
    assert all(checks.values()), checks
    quantities = {"forward_scale": k, "inversion_radius": inversion_radius,
                  "inverse_center_distance": center_distance, "folded_radius": folded_radius,
                  "radial_factor": radial_factor, "pairwise_factor": pairwise_factor,
                  "active_inversion_margin_after_radius": active_margin,
                  "folded_center_margin_after_radius": center_margin}
    result = {
        "scope": "Exact rational enclosures with Python integer checks; generic Lean theorems are separate. Float display values are rounded and are not interval endpoints.",
        "axis_branch": ["positive", "middle", "middle"],
        "size": str(size), "widths": [str(v) for v in widths],
        "constant": [str(v) for v in constant], "threshold": str(threshold),
        "root_bracket_H_lower_minus_K": str(h(lower) - size),
        "root_bracket_K_minus_H_upper": str(size - h(upper)),
        "ball_radius": str(radius.lo),
        "point_enclosures": [v.record() for v in point],
        "fold_margin_enclosures": [v.record() for v in fold_margins],
        "quantities": {name: value.record() for name, value in quantities.items()},
        "maximum_component_upper": str(maximum_component), "checks": checks,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"file": str(args.out), "checks": checks,
                      "radial_factor_upper_display": float(radial_factor.hi),
                      "pairwise_factor_upper_display": float(pairwise_factor.hi)}, indent=2))


if __name__ == "__main__":
    main()
