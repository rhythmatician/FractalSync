"""Outward dyadic ball enclosures for the finite two-depth signed zero set.

SPDX-License-Identifier: GPL-3.0-only
Offline research only. This is conventional interval verification of an explicit
real-arithmetic model, not Lean-verified code or an IEEE shader error bound.
Every arithmetic endpoint is an integer multiple of 2**-128. Inconclusive
enclosures are reported as unknown, never as a collision or a safe passage.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
from math import isqrt
from pathlib import Path
import time
from typing import Sequence

BITS = 128
UNIT = 1 << BITS
HERE = Path(__file__).resolve().parent


def ceil_div(a: int, b: int) -> int:
    return -((-a) // b)


@dataclass(frozen=True)
class Interval:
    lo: int
    hi: int

    def __post_init__(self) -> None:
        if self.lo > self.hi:
            raise ValueError("Reversed interval")

    @staticmethod
    def exact(value: str | int | Fraction) -> Interval:
        q = Fraction(value)
        return Interval(q.numerator * UNIT // q.denominator,
                        ceil_div(q.numerator * UNIT, q.denominator))

    @staticmethod
    def point(encoded: int) -> Interval:
        return Interval(encoded, encoded)

    def __add__(self, other: Interval) -> Interval:
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def __neg__(self) -> Interval:
        return Interval(-self.hi, -self.lo)

    def __sub__(self, other: Interval) -> Interval:
        return self + (-other)

    def __mul__(self, other: Interval) -> Interval:
        values = [a * b for a in (self.lo, self.hi) for b in (other.lo, other.hi)]
        return Interval(min(values) // UNIT, ceil_div(max(values), UNIT))

    def __truediv__(self, other: Interval) -> Interval:
        if other.lo <= 0 <= other.hi:
            raise ZeroDivisionError("Interval denominator contains zero")
        pairs = [(a * UNIT, b) for a in (self.lo, self.hi)
                 for b in (other.lo, other.hi)]
        return Interval(min(a // b for a, b in pairs),
                        max(ceil_div(a, b) for a, b in pairs))

    def square(self) -> Interval:
        low = 0 if self.lo <= 0 <= self.hi else min(self.lo**2, self.hi**2)
        high = max(self.lo**2, self.hi**2)
        return Interval(low // UNIT, ceil_div(high, UNIT))

    def sqrt(self) -> Interval:
        if self.lo < 0:
            raise ValueError("Negative square-root input")
        low = isqrt(self.lo * UNIT)
        high = isqrt(self.hi * UNIT)
        if high * high < self.hi * UNIT:
            high += 1
        return Interval(low, high)

    def abs(self) -> Interval:
        if self.lo >= 0:
            return self
        if self.hi <= 0:
            return -self
        return Interval(0, max(-self.lo, self.hi))

    def maximum(self, other: Interval) -> Interval:
        return Interval(max(self.lo, other.lo), max(self.hi, other.hi))

    def minimum(self, other: Interval) -> Interval:
        return Interval(min(self.lo, other.lo), min(self.hi, other.hi))

    def hull(self, other: Interval) -> Interval:
        return Interval(min(self.lo, other.lo), max(self.hi, other.hi))

    def midpoint(self) -> int:
        return (self.lo + self.hi) // 2

    def split(self) -> tuple[Interval, Interval]:
        mid = self.midpoint()
        return Interval(self.lo, mid), Interval(mid, self.hi)

    def floats(self) -> list[float]:
        """Display only. The verification never consumes these approximations."""
        return [self.lo / UNIT, self.hi / UNIT]


ZERO = Interval.exact(0)
ONE = Interval.exact(1)
TWO = Interval.exact(2)
THREE = Interval.exact(3)
CSIZE = tuple(Interval.exact(v) for v in ("1.0084", "1", "1.0084"))
CY, CZ = Interval.exact("-.03052"), Interval.exact("-.1194")
RHO = (CY.square() + CZ.square()).sqrt()
OFFSET = tuple(Interval.exact(v) for v in (".55552", ".48148", "-.1852"))
MENGER_OFFSET = tuple(Interval.exact(v) for v in ("1.4898", "1.95918", "1.10202"))
FLOOR = Interval.exact("1e-30")
Vector = tuple[Interval, Interval, Interval]
Center = tuple[int, int, int]


def interval_vector(values: Sequence[Interval]) -> Vector:
    if len(values) != 3:
        raise ValueError("Expected three coordinates")
    return values[0], values[1], values[2]


def vector(values: Sequence[str | int | Fraction]) -> Vector:
    if len(values) != 3:
        raise ValueError("Expected three coordinates")
    return Interval.exact(values[0]), Interval.exact(values[1]), Interval.exact(values[2])


def norm(values: Sequence[Interval]) -> Interval:
    return sum_intervals([v.square() for v in values]).sqrt()


def sum_intervals(values: Sequence[Interval]) -> Interval:
    answer = ZERO
    for value in values:
        answer = answer + value
    return answer


@dataclass(frozen=True)
class Ball:
    center: Center
    radius: int

    def __post_init__(self) -> None:
        if self.radius < 0:
            raise ValueError("Ball radius must be nonnegative")

    def point_intervals(self) -> Vector:
        return interval_vector([Interval.point(v) for v in self.center])

    def norm_bounds(self) -> Interval:
        d = norm(self.point_intervals())
        return Interval(max(0, d.lo - self.radius), d.hi + self.radius)


def recenter(values: Vector, radius: int) -> Ball:
    center = values[0].midpoint(), values[1].midpoint(), values[2].midpoint()
    errors = [max(abs(v.lo - c), abs(v.hi - c)) for v, c in zip(values, center)]
    error_squared = sum(v * v for v in errors)
    error = isqrt(error_squared)
    if error * error < error_squared:
        error += 1
    return Ball(center, radius + error)


def sort_abs(values: Vector) -> Vector:
    # Sorting is nonexpansive in Euclidean norm. This comparison network also
    # encloses sorted center coordinates if interval endpoints overlap.
    x, y, z = (v.abs() for v in values)
    x, y = x.maximum(y), x.minimum(y)
    x, z = x.maximum(z), x.minimum(z)
    y, z = y.maximum(z), y.minimum(z)
    return x, y, z


def reflected_minimum(z: Interval, threshold: Interval) -> Interval:
    # max(z, 2h-z) is the exact reflection z<h ? 2h-z : z.
    return z.maximum(TWO * threshold - z)


def terminal_enclosure(ball: Ball) -> Interval:
    values = interval_vector([x - o for x, o in zip(ball.point_intervals(), OFFSET)])
    x, y, z = sort_abs(values)
    ball = recenter((x, y, reflected_minimum(z, ONE / THREE)), ball.radius)
    results: list[Interval] = []
    for count in range(6):
        d = ball.norm_bounds()
        can_stop = count == 5 or d.hi >= 10 * UNIT
        must_stop = count == 5 or d.lo >= 10 * UNIT
        if can_stop:
            terminal_x = Interval(ball.center[0] - ball.radius,
                                  ball.center[0] + ball.radius)
            results.append((terminal_x - MENGER_OFFSET[0]) /
                           Interval.exact(3**count))
        if must_stop:
            break
        values = interval_vector([THREE * (v - o) + o
                                  for v, o in zip(ball.point_intervals(), MENGER_OFFSET)])
        x, y, z = sort_abs(values)
        ball = recenter((x, y, reflected_minimum(z, MENGER_OFFSET[2] / THREE)),
                        3 * ball.radius)
    answer = results[0]
    for result in results[1:]:
        answer = answer.hull(result)
    return answer


@lru_cache(maxsize=65536)
def parameters(k: Interval, r: Interval) -> tuple[Interval, Vector]:
    v = RHO / (k - ONE)
    cx = TWO * CSIZE[0] - (k + ONE) * v * r
    size = k * v.square() * (ONE + r.square())
    return size, (cx, CY, CZ)


@dataclass(frozen=True)
class Exclusion:
    excluded: bool
    reason: str
    layer_signs: tuple[int, ...]
    terminal_ranges: tuple[Interval, ...]
    maximum_radius: int
    minimum_folded_norm: int
    maximum_coordinate: int


def exclude_ball(initial: Ball, k: Interval, r: Interval) -> Exclusion:
    """Enclose every point of the ball for every (k,r) in the rectangle.

    For each fold use its global Euclidean 1-Lipschitz bound. The radial map
    max(1,K/||y||²)y is continuous, piecewise C¹ and has derivative norm at
    most max(1,K/(d-R)²) on a convex ball avoiding the origin. At the center,
    changing K changes the output by at most |delta K|/d. We include all
    center-rounding and translation uncertainty in the outgoing radius.
    """
    size, constant = parameters(k, r)
    if k.lo <= UNIT or size.lo <= 0:
        raise ValueError("Need k>1 and Size>0")
    size0 = Interval.point(size.midpoint())
    size_error = Interval.point(max(size0.lo - size.lo, size.hi - size0.hi))
    ball = initial
    maximum_radius, minimum_norm, maximum_coordinate = ball.radius, 1 << 1000, 0
    terminals: list[Interval] = []
    signs: list[int] = []

    def result(reason: str, success: bool = False) -> Exclusion:
        return Exclusion(success, reason, tuple(signs), tuple(terminals),
                         maximum_radius, minimum_norm, maximum_coordinate)

    for depth in range(1, 13):
        outer_bound = max(abs(v) for v in ball.center) + ball.radius
        maximum_coordinate = max(maximum_coordinate, outer_bound)
        if outer_bound >= 60 * UNIT:
            return result("outer_bailout_not_excluded")
        values = interval_vector([TWO * x.maximum(-a).minimum(a) - x
                                  for x, a in zip(ball.point_intervals(), CSIZE)])
        folded = recenter(values, ball.radius)
        d = norm(folded.point_intervals())
        lower = d.lo - folded.radius
        minimum_norm = min(minimum_norm, lower)
        if lower <= 0 or Interval.point(lower).square().lo <= FLOOR.hi:
            return result("radius_floor_not_excluded")
        spatial_lip = ONE.maximum(size / Interval.point(lower).square())
        propagated = spatial_lip * Interval.point(folded.radius)
        parameter_error = size_error / d
        center_scale = ONE.maximum(size0 / sum_intervals(
            [v.square() for v in folded.point_intervals()]))
        values = interval_vector([center_scale * v + c
                                  for v, c in zip(folded.point_intervals(), constant)])
        ball = recenter(values, propagated.hi + parameter_error.hi)
        maximum_radius = max(maximum_radius, ball.radius)
        if depth >= 11:
            value = terminal_enclosure(ball)
            terminals.append(value)
            sign = 1 if value.lo > 0 else -1 if value.hi < 0 else 0
            signs.append(sign)
            if sign == 0:
                return result("terminal_zero_not_excluded")
    return result("both_layers_excluded", True)


def segment_ball(a: Vector, b: Vector, camera_radius: int) -> Ball:
    middle = interval_vector([(x + y) / TWO for x, y in zip(a, b)])
    half_length = (norm([x - y for x, y in zip(a, b)]) / TWO).hi
    return recenter(middle, half_length + camera_radius)


@dataclass(frozen=True)
class NativeEllipse:
    """Exact algebraic parameter domain of the sinusoidal native loop.

    u=(k-k0)/((k0-1)*a)=sin(2*pi*s) and
    v=(r-r0-b)/b=-cos(2*pi*s), hence u²+v²=1. Pruning boxes
    whose outward polynomial range excludes 1 requires no numerical trig.
    """
    k0: Interval
    r0: Interval
    a: Interval
    b: Interval

    def __post_init__(self) -> None:
        if self.k0.lo <= UNIT or min(self.a.lo, self.b.lo) <= 0:
            raise ValueError("Ellipse needs k0>1 and positive amplitudes")

    def bounding_box(self) -> tuple[Interval, Interval]:
        half_width = ((self.k0 - ONE) * self.a).hi
        return (Interval(self.k0.lo - half_width, self.k0.hi + half_width),
                Interval(self.r0.lo, (self.r0 + TWO * self.b).hi))

    def may_intersect(self, k: Interval, r: Interval) -> bool:
        u = (k - self.k0) / ((self.k0 - ONE) * self.a)
        v = (r - self.r0 - self.b) / self.b
        squared = u.square() + v.square()
        return squared.lo <= UNIT <= squared.hi


@dataclass(frozen=True)
class Cell:
    a: Vector
    b: Vector
    k: Interval
    r: Interval
    spatial_depth: int = 0
    parameter_depth: int = 0


def verify_cell(cell: Cell, camera_radius: int, max_space_depth: int,
                max_parameter_depth: int, limit: int,
                ellipse: NativeEllipse | None = None) -> dict[str, int | float | str | bool | list[float]]:
    pending = [cell]
    checked = accepted = unknown = 0
    outside_parameter_domain = 0
    reasons: dict[str, int] = {}
    first_unknown: list[float] = []
    worst_radius = 0
    while pending and checked < limit:
        current = pending.pop()
        if ellipse is not None and not ellipse.may_intersect(current.k, current.r):
            outside_parameter_domain += 1
            continue
        check = exclude_ball(segment_ball(current.a, current.b, camera_radius),
                             current.k, current.r)
        checked += 1
        worst_radius = max(worst_radius, check.maximum_radius)
        if check.excluded:
            accepted += 1
            continue
        spatial = (norm([x - y for x, y in zip(current.a, current.b)]) / TWO).hi
        # Parameter derivatives are anisotropic: changing k by .001 can have
        # a larger effect than changing r by .001. This selects subdivisions
        # only; acceptance always uses the enclosure above.
        kw = 16 * (current.k.hi - current.k.lo)
        rw = 2 * (current.r.hi - current.r.lo)
        can_space = current.spatial_depth < max_space_depth and spatial > 0
        can_parameter = current.parameter_depth < max_parameter_depth and max(kw, rw) > 0
        if can_space and (not can_parameter or spatial > max(kw, rw)):
            mid = interval_vector([(x + y) / TWO for x, y in zip(current.a, current.b)])
            pending.extend([Cell(current.a, mid, current.k, current.r,
                                 current.spatial_depth + 1, current.parameter_depth),
                            Cell(mid, current.b, current.k, current.r,
                                 current.spatial_depth + 1, current.parameter_depth)])
        elif can_parameter:
            if kw >= rw:
                left, right = current.k.split()
                pending.extend([Cell(current.a, current.b, child, current.r,
                                     current.spatial_depth, current.parameter_depth + 1)
                                for child in (left, right)])
            else:
                left, right = current.r.split()
                pending.extend([Cell(current.a, current.b, current.k, child,
                                     current.spatial_depth, current.parameter_depth + 1)
                                for child in (left, right)])
        else:
            unknown += 1
            reasons[check.reason] = reasons.get(check.reason, 0) + 1
            if not first_unknown:
                first_unknown = current.k.floats() + current.r.floats()
            # A failed leaf suffices to reject this whole-tube claim. Other
            # leaves can be pursued in a separate smaller-budget experiment.
            break
    unknown += len(pending)
    return {"complete_exclusion": unknown == 0 and not pending,
            "evaluated_cells": checked, "accepted_leaves": accepted,
            "boxes_disjoint_from_parameter_domain": outside_parameter_domain,
            "unknown_or_unprocessed_leaves": unknown,
            "first_unknown_reason": next(iter(reasons), "budget" if pending else "none"),
            "first_unknown_kr": first_unknown,
            "largest_intermediate_ball_radius_display": worst_radius / UNIT}


def decimal_data(path: Path) -> dict:
    # parse_float=str preserves every declared decimal; the enclosure does not
    # import binary64 approximation as an exact real coordinate silently.
    return json.loads(path.read_text(), parse_float=str)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--amplitude", choices=["static", "small", "modest", "medium", "larger"], default="static")
    parser.add_argument("--radius", default=".0002")
    parser.add_argument("--target", choices=["eye", "route"], default="eye")
    parser.add_argument("--domain", choices=["rectangle", "loop"], default="rectangle")
    parser.add_argument("--limit", type=int, default=100000)
    parser.add_argument("--space-depth", type=int, default=8)
    parser.add_argument("--parameter-depth", type=int, default=22)
    parser.add_argument("--out", type=Path, default=HERE / "evidence")
    args = parser.parse_args()
    if Fraction(args.radius) < 0:
        parser.error("Camera radius must be nonnegative")
    args.out.mkdir(parents=True, exist_ok=True)
    spec_file = args.out / "morphology_motion_spec.json"
    route_file = args.out / "morphology_passages_static_s0000_n64_path.json"
    spec = decimal_data(spec_file)
    amplitude = next(v for v in spec["amplitudes"] if v["name"] == args.amplitude)
    # Pad sampled-spec endpoint decimals by 1e-14, exceeding their binary64
    # rounding discrepancy. The verified family is precisely this real box.
    pad = Interval.exact("1e-14")
    k = Interval(Interval.exact(amplitude["k_interval"][0]).lo - pad.hi,
                 Interval.exact(amplitude["k_interval"][1]).hi + pad.hi)
    r = Interval(Interval.exact(amplitude["r_interval"][0]).lo - pad.hi,
                 Interval.exact(amplitude["r_interval"][1]).hi + pad.hi)
    ellipse = None
    if args.domain == "loop":
        ellipse = NativeEllipse(Interval.exact(spec["k0"]), Interval.exact(spec["r0"]),
                                Interval.exact(amplitude["a"]), Interval.exact(amplitude["b"]))
        k, r = ellipse.bounding_box()
    radius = Interval.exact(args.radius).hi
    eye = vector(spec["eye0"])
    vertices = [eye, eye] if args.target == "eye" else [vector(v) for v in decimal_data(route_file)["path_world"]]
    if len(vertices) < 2:
        parser.error("A route must contain at least two vertices")
    started = time.monotonic()
    cells = []
    for i, (a, b) in enumerate(zip(vertices, vertices[1:])):
        result = verify_cell(Cell(a, b, k, r), radius, args.space_depth,
                             args.parameter_depth, args.limit, ellipse)
        cells.append({"edge": i, **result})
        print(json.dumps({"edge": i, **result}), flush=True)
        if not result["complete_exclusion"]:
            break
    report = {"model": "Exact real map with listed decimal constants and native chart, 12 outer stages, inner Menger bailout and 5-stage cap, zero terminal offset",
              "method": "Outward dyadic arithmetic with Euclidean ball propagation and adaptive subdivision",
              "bits": BITS, "amplitude": args.amplitude, "target": args.target,
              "camera_radius_decimal": args.radius,
              "k_interval_encoded": [str(k.lo), str(k.hi)],
              "r_interval_encoded": [str(r.lo), str(r.hi)],
              "display_k_interval": k.floats(), "display_r_interval": r.floats(),
              "domain": args.domain,
              "parameter_scope": ("Every point of the exact native ellipse containing the continuous morphology loop"
                                  if ellipse is not None else "Entire Cartesian (k,r) rectangle, not merely sampled phases"),
              "ellipse_constants": {name: spec[name] for name in ["k0", "r0"]} | {name: amplitude[name] for name in ["a", "b"]} if ellipse is not None else None,
              "enclosure_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "subdivision_limits": {"space_depth": args.space_depth, "parameter_depth": args.parameter_depth, "field_evaluations_per_edge": args.limit},
              "spec_sha256": hashlib.sha256(spec_file.read_bytes()).hexdigest(),
              "path_sha256": hashlib.sha256(route_file.read_bytes()).hexdigest() if args.target == "route" else None,
              "edge_count": len(vertices) - 1, "checked_edges": len(cells),
              "complete_exclusion": len(cells) == len(vertices) - 1 and all(c["complete_exclusion"] for c in cells),
              "seconds": time.monotonic() - started,
              "cells": cells,
              "trust_boundary": "Conventional enclosure algorithm implemented with exact integers; not a Lean proof of this program, a shader-float certificate, a distance estimate, or a global topology theorem."}
    suffix = "_loop" if ellipse is not None else ""
    name = f"morphology_enclosure_{args.target}_{args.amplitude}{suffix}.json"
    (args.out / name).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
