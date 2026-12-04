"""Independent arithmetic and containment checks for morphology_enclosure.

SPDX-License-Identifier: GPL-3.0-only
Primitive endpoints, terminal values, segment coverage and selected outer
orbits are checked against exact Fraction arithmetic. General chart orbits
also receive a separately implemented 160-digit Decimal sampling check.
Sampling is a regression check of the enclosure implementation, not a proof
of the universal bounds or a certificate for shader floating-point behavior.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Sequence, TypedDict, cast

import morphology_enclosure as enc


FVec = tuple[Fraction, Fraction, Fraction]
DVec = tuple[Decimal, Decimal, Decimal]
SEED = 283360
DECIMAL_PRECISION = 160
DECIMAL_SQUARED_TOLERANCE = Decimal("1e-120")
HERE = Path(__file__).resolve().parent
MOTION_SPEC = HERE / "evidence" / "morphology_motion_spec.json"

# Independent exact-decimal reference constants, not interval midpoints.
CS = (Fraction("1.0084"), Fraction(1), Fraction("1.0084"))
C_Y, C_Z = Fraction("-.03052"), Fraction("-.1194")
RHO_SQUARED = C_Y * C_Y + C_Z * C_Z
OFF = (Fraction(".55552"), Fraction(".48148"), Fraction("-.1852"))
MN = (Fraction("1.4898"), Fraction("1.95918"), Fraction("1.10202"))
EYE = (Fraction("1.9948712915038336"), Fraction(".1436340554860071"),
       Fraction(".9657207673063857"))
K0 = Fraction("1.1268922430225832")
R0 = Fraction(".022578768943496443")


def fvec(values: Sequence[Fraction]) -> FVec:
    if len(values) != 3:
        raise ValueError("Expected three coordinates")
    return values[0], values[1], values[2]


def dvec(values: Sequence[Decimal]) -> DVec:
    if len(values) != 3:
        raise ValueError("Expected three coordinates")
    return values[0], values[1], values[2]


def rational(encoded: int) -> Fraction:
    return Fraction(encoded, enc.UNIT)


def bounds(interval: enc.Interval) -> tuple[Fraction, Fraction]:
    return rational(interval.lo), rational(interval.hi)


def contains(interval: enc.Interval, value: Fraction, label: str) -> None:
    low, high = bounds(interval)
    if not low <= value <= high:
        raise AssertionError(f"{label}: rational value outside interval")


def contains_range(interval: enc.Interval, low: Fraction, high: Fraction,
                   label: str) -> None:
    contains(interval, low, label + " lower")
    contains(interval, high, label + " upper")


def sample_interval(interval: enc.Interval, rng: random.Random) -> Fraction:
    return rational(interval.lo) + rational(interval.hi - interval.lo) * Fraction(
        rng.randrange(65537), 65536)


def squared_norm(point: FVec) -> Fraction:
    return sum((v * v for v in point), Fraction(0))


def ball_contains(ball: enc.Ball, point: FVec, label: str) -> None:
    difference = fvec([v - rational(c) for v, c in zip(point, ball.center)])
    if squared_norm(difference) > rational(ball.radius) ** 2:
        raise AssertionError(f"{label}: exact point outside ball")


def unit_samples(rng: random.Random, count: int) -> list[FVec]:
    samples: list[FVec] = [(Fraction(0), Fraction(0), Fraction(0))]
    for axis in range(3):
        for sign in (-1, 1):
            values = [Fraction(0), Fraction(0), Fraction(0)]
            values[axis] = Fraction(sign)
            samples.append(fvec(values))
    samples.append((Fraction(3, 5), Fraction(4, 5), Fraction(0)))
    for _ in range(max(0, count - len(samples))):
        values = [rng.randrange(-1000, 1001) for _ in range(3)]
        denominator = max(1, sum(abs(v) for v in values))
        samples.append(fvec([Fraction(v, denominator) for v in values]))
    return samples


def ball_points(ball: enc.Ball, rng: random.Random, count: int) -> list[FVec]:
    points = [fvec([rational(c) + rational(ball.radius) * v
                    for c, v in zip(ball.center, direction)])
              for direction in unit_samples(rng, count)]
    for point in points:
        ball_contains(ball, point, "input sampling")
    return points


def primitive_checks(rng: random.Random) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for a in range(-71, 72):
        for b in range(-13, 14):
            if b == 0:
                continue
            q = Fraction(a, b)
            ceiling = enc.ceil_div(a, b)
            assert Fraction(ceiling - 1) < q <= ceiling
            counts["ceil_div_signed_denominators"] += 1
    for _ in range(256):
        q = Fraction(rng.randrange(-10**9, 10**9), rng.randrange(1, 10000))
        value = enc.Interval.exact(q)
        contains(value, q, "exact conversion")
        assert rational(value.lo + 1) > q and rational(value.hi - 1) < q
        counts["non_dyadic_conversion"] += 1

    special = [enc.Interval(-5, -1), enc.Interval(1, 5), enc.Interval(-3, 4),
               enc.Interval(-enc.UNIT, -enc.UNIT), enc.Interval(0, 0),
               enc.Interval(enc.UNIT - 1, enc.UNIT + 1)]
    intervals = special + [enc.Interval(*(sorted(
        [rng.randrange(-4 * enc.UNIT, 4 * enc.UNIT) for _ in range(2)])))
        for _ in range(256)]
    pairs = [(a, b) for a in special for b in special]
    pairs += [(a, rng.choice(intervals)) for a in intervals]
    for a, b in pairs:
        al, ah = bounds(a)
        bl, bh = bounds(b)
        contains_range(a + b, al + bl, ah + bh, "addition")
        contains_range(a - b, al - bh, ah - bl, "subtraction")
        products = [x * y for x in (al, ah) for y in (bl, bh)]
        contains_range(a * b, min(products), max(products), "multiplication")
        contains_range(a.maximum(b), max(al, bl), max(ah, bh), "maximum")
        contains_range(a.minimum(b), min(al, bl), min(ah, bh), "minimum")
        contains_range(a.hull(b), min(al, bl), max(ah, bh), "hull")
        counts["binary_endpoint_ranges"] += 6
        if bl <= 0 <= bh:
            try:
                a / b
            except ZeroDivisionError:
                counts["zero_denominator_rejections"] += 1
            else:
                raise AssertionError("Division accepted an interval containing zero")
        else:
            ratios = [x / y for x in (al, ah) for y in (bl, bh)]
            contains_range(a / b, min(ratios), max(ratios), "division")
            counts["negative_denominator_ranges" if bh < 0 else
                   "positive_denominator_ranges"] += 1
    for a in intervals:
        al, ah = bounds(a)
        low_square = Fraction(0) if al <= 0 <= ah else min(al * al, ah * ah)
        high_square = max(al * al, ah * ah)
        contains_range(a.square(), low_square, high_square, "square")
        low_abs = Fraction(0) if al <= 0 <= ah else min(abs(al), abs(ah))
        contains_range(a.abs(), low_abs, max(abs(al), abs(ah)), "absolute value")
        contains_range(-a, -ah, -al, "negation")
        left, right = a.split()
        assert left.lo == a.lo and left.hi == right.lo and right.hi == a.hi
        assert a.lo <= left.hi <= a.hi
        counts["unary_ranges_and_split_cover"] += 4
        positive = a.abs()
        root = positive.sqrt()
        assert rational(root.lo) ** 2 <= rational(positive.lo)
        assert rational(root.lo + 1) ** 2 > rational(positive.lo)
        assert rational(root.hi) ** 2 >= rational(positive.hi)
        if root.hi > 0:
            assert rational(root.hi - 1) ** 2 < rational(positive.hi)
        counts["sqrt_exact_squared_endpoint_checks"] += 1
    return dict(counts)


def sign_quadratic(a: Fraction, b: Fraction, radicand: Fraction) -> int:
    """Exact sign of a+b*sqrt(radicand), using rational comparisons only."""
    if radicand <= 0:
        raise ValueError("Need positive radicand")
    if b == 0:
        return (a > 0) - (a < 0)
    if a == 0:
        return (b > 0) - (b < 0)
    if a > 0 and b > 0:
        return 1
    if a < 0 and b < 0:
        return -1
    difference = a * a - b * b * radicand
    sign = (difference > 0) - (difference < 0)
    return sign if a > 0 else -sign


def parameter_checks(rng: random.Random) -> int:
    count = 0
    for _ in range(64):
        k0 = Fraction(rng.randrange(11000, 13000), 10000)
        r0 = Fraction(rng.randrange(-1000, 1001), 10000)
        ki = enc.Interval(enc.Interval.exact(k0).lo,
                          enc.Interval.exact(k0 + Fraction(1, 10000)).hi)
        ri = enc.Interval(enc.Interval.exact(r0).lo,
                          enc.Interval.exact(r0 + Fraction(1, 1000)).hi)
        size, constant = enc.parameters(ki, ri)
        for k, r in [(rational(ki.lo), rational(ri.lo)),
                     (rational(ki.hi), rational(ri.hi)),
                     (sample_interval(ki, rng), sample_interval(ri, rng))]:
            actual_size = k * RHO_SQUARED * (1 + r * r) / (k - 1) ** 2
            contains(size, actual_size, "native chart size")
            alpha = (k + 1) * r / (k - 1)
            lo, hi = bounds(constant[0])
            assert sign_quadratic(2 * CS[0] - lo, -alpha, RHO_SQUARED) >= 0
            assert sign_quadratic(hi - 2 * CS[0], alpha, RHO_SQUARED) >= 0
            contains(constant[1], C_Y, "constant y")
            contains(constant[2], C_Z, "constant z")
            count += 1
    return count


class EllipseAmplitude(TypedDict):
    name: str
    a: Fraction
    b: Fraction


class EllipseSpec(TypedDict):
    k0: Fraction
    r0: Fraction
    amplitudes: list[EllipseAmplitude]


def native_ellipse_checks(rng: random.Random) -> dict[str, int]:
    """Exact rational points on the circle cannot be removed by interval pruning.

    t -> ((1-t²)/(1+t²), 2t/(1+t²)) supplies rational circle points;
    all four axes are explicit, including the missing stereographic endpoint.
    The actual saved decimal constants define the tested ellipses.
    """
    spec = cast(EllipseSpec, json.loads(MOTION_SPEC.read_text(), parse_float=Fraction))
    k0, r0 = Fraction(spec["k0"]), Fraction(spec["r0"])
    circle: list[tuple[Fraction, Fraction]] = [
        (Fraction(1), Fraction(0)), (Fraction(-1), Fraction(0)),
        (Fraction(0), Fraction(1)), (Fraction(0), Fraction(-1))]
    for _ in range(64):
        t = Fraction(rng.randrange(-1000, 1001), rng.randrange(1, 1001))
        circle.append(((1 - t * t) / (1 + t * t), 2 * t / (1 + t * t)))
    counts: Counter[str] = Counter()
    for amplitude in spec["amplitudes"]:
        a, b = Fraction(amplitude["a"]), Fraction(amplitude["b"])
        if a == 0 or b == 0:
            continue
        ellipse = enc.NativeEllipse(enc.Interval.exact(k0), enc.Interval.exact(r0),
                                    enc.Interval.exact(a), enc.Interval.exact(b))
        k_bounds, r_bounds = ellipse.bounding_box()
        half_width = (k0 - 1) * a
        contains_range(k_bounds, k0 - half_width, k0 + half_width, "ellipse k bounding box")
        contains_range(r_bounds, r0, r0 + 2 * b, "ellipse r bounding box")
        counts["exact_spec_ellipses"] += 1
        for u, v in circle:
            assert u * u + v * v == 1
            kval, rval = k0 + half_width * u, r0 + b + b * v
            contains(k_bounds, kval, "circle point in k bounding box")
            contains(r_bounds, rval, "circle point in r bounding box")
            assert ellipse.may_intersect(enc.Interval.exact(kval), enc.Interval.exact(rval))
            counts["rational_circle_points_retained"] += 1
            current_k, current_r = k_bounds, r_bounds
            for depth in range(16):
                candidates = ([(child, current_r) for child in current_k.split()]
                              if depth % 2 == 0 else
                              [(current_k, child) for child in current_r.split()])
                containing: list[tuple[enc.Interval, enc.Interval]] = []
                for child_k, child_r in candidates:
                    kl, kh = bounds(child_k)
                    rl, rh = bounds(child_r)
                    if kl <= kval <= kh and rl <= rval <= rh:
                        assert ellipse.may_intersect(child_k, child_r)
                        containing.append((child_k, child_r))
                        counts["subdivision_children_containing_circle_point_retained"] += 1
                assert containing
                current_k, current_r = containing[0]

        # The domain is the ellipse itself, not its filled interior.
        off_circle = [(Fraction(0), Fraction(0))]
        off_circle += [(Fraction(u), Fraction(v)) for u in (-1, 1) for v in (-1, 1)]
        off_circle += [(Fraction(2), Fraction(0)), (Fraction(0), Fraction(-2))]
        for u, v in off_circle:
            kval, rval = k0 + half_width * u, r0 + b + b * v
            assert u * u + v * v != 1
            assert not ellipse.may_intersect(enc.Interval.exact(kval), enc.Interval.exact(rval))
            # Separated small neighborhoods are rejected too, not just singleton inputs.
            kbox = enc.Interval(enc.Interval.exact(kval - half_width / 100).lo,
                                enc.Interval.exact(kval + half_width / 100).hi)
            rbox = enc.Interval(enc.Interval.exact(rval - b / 100).lo,
                                enc.Interval.exact(rval + b / 100).hi)
            assert not ellipse.may_intersect(kbox, rbox)
            counts["center_and_outside_neighborhoods_rejected"] += 1

        origin = enc.vector((0, 0, 0))
        outside = enc.verify_cell(
            enc.Cell(origin, origin, enc.Interval.exact(k0), enc.Interval.exact(r0 + b)),
            enc.Interval.exact(".0002").hi, 0, 0, 1, ellipse)
        assert outside["complete_exclusion"] is True
        assert outside["evaluated_cells"] == 0 and outside["accepted_leaves"] == 0
        assert outside["boxes_disjoint_from_parameter_domain"] == 1
        counts["empty_parameter_intersections_pruned_without_spatial_acceptance"] += 1
        on_circle = enc.verify_cell(
            enc.Cell(origin, origin, enc.Interval.exact(k0 + half_width), enc.Interval.exact(r0 + b)),
            enc.Interval.exact(".0002").hi, 0, 0, 1, ellipse)
        assert on_circle["complete_exclusion"] is False
        assert on_circle["evaluated_cells"] == 1
        assert on_circle["boxes_disjoint_from_parameter_domain"] == 0
        assert on_circle["first_unknown_reason"] == "radius_floor_not_excluded"
        counts["on_ellipse_guard_failures_not_pruned"] += 1
    assert counts["exact_spec_ellipses"] >= 1
    return dict(counts)


def terminal_fraction(point: FVec) -> tuple[Fraction, int]:
    z = sorted([abs(v - offset) for v, offset in zip(point, OFF)], reverse=True)
    z[2] = Fraction(1, 3) + abs(z[2] - Fraction(1, 3))
    count = 0
    while count < 5 and sum(v * v for v in z) < 100:
        z = sorted([abs(3 * v - 2 * offset) for v, offset in zip(z, MN)], reverse=True)
        threshold = MN[2] / 3
        z[2] = threshold + abs(z[2] - threshold)
        count += 1
    return (z[0] - MN[0]) / 3**count, count


def terminal_checks(rng: random.Random) -> dict[str, int]:
    cases: list[enc.Ball] = []
    for count in range(6):
        z = (MN[0] + (12 - MN[0]) / 3**count, MN[1] / 2, MN[2] / 2)
        point = fvec([a + b for a, b in zip(z, OFF)])
        assert terminal_fraction(point)[1] == count
        cases.append(enc.recenter(enc.vector(point), enc.Interval.exact("1e-8").hi))
    # An exact guard boundary and a ball crossing the discontinuous equal-coordinate case.
    for z in [(Fraction(8), Fraction(24, 5), Fraction(18, 5)),
              (Fraction(57735, 10000),) * 3]:
        point = fvec([a + b for a, b in zip(z, OFF)])
        cases.append(enc.recenter(enc.vector(point), enc.Interval.exact(".03").hi))
    for _ in range(32):
        point = fvec([Fraction(rng.randrange(-800, 801), 100) for _ in range(3)])
        radius = rng.choice(["0", "1e-8", ".02", ".5", "2"])
        cases.append(enc.recenter(enc.vector(point), enc.Interval.exact(radius).hi))
    counts: Counter[str] = Counter()
    for ball in cases:
        interval = enc.terminal_enclosure(ball)
        for point in ball_points(ball, rng, 16):
            value, count = terminal_fraction(point)
            contains(interval, value, "actual stopped terminal")
            counts[f"actual_stop_count_{count}"] += 1
    counts["balls"] = len(cases)
    return dict(counts)


def segment_checks(rng: random.Random) -> int:
    checked = 0
    for _ in range(32):
        a = fvec([Fraction(rng.randrange(-300, 301), 97) for _ in range(3)])
        b = fvec([Fraction(rng.randrange(-300, 301), 89) for _ in range(3)])
        radius = Fraction(1, 5000)
        ball = enc.segment_ball(enc.vector(a), enc.vector(b), enc.Interval.exact(radius).hi)
        for direction in unit_samples(rng, 16):
            for t in (Fraction(0), Fraction(1, 2), Fraction(1), Fraction(rng.randrange(65), 64)):
                point = fvec([(1 - t) * x + t * y + radius * u
                              for x, y, u in zip(a, b, direction)])
                ball_contains(ball, point, "entire-radius segment sample")
                checked += 1
    return checked


@dataclass(frozen=True)
class Trace:
    outer_balls: list[enc.Ball]
    terminal_inputs: list[enc.Ball]
    terminal_ranges: list[enc.Interval]
    exclusion: enc.Exclusion


def capture_trace(ball: enc.Ball, k: enc.Interval, r: enc.Interval) -> Trace:
    """Observe the implementation's actual balls, without reimplementing its recurrence."""
    original_recenter = enc.recenter
    original_terminal = enc.terminal_enclosure
    outer_balls: list[enc.Ball] = []
    terminal_inputs: list[enc.Ball] = []
    terminal_ranges: list[enc.Interval] = []
    in_terminal = False

    def recording_recenter(values: enc.Vector, radius: int) -> enc.Ball:
        result = original_recenter(values, radius)
        if not in_terminal:
            outer_balls.append(result)
        return result

    def recording_terminal(value: enc.Ball) -> enc.Interval:
        nonlocal in_terminal
        in_terminal = True
        try:
            result = original_terminal(value)
        finally:
            in_terminal = False
        terminal_inputs.append(value)
        terminal_ranges.append(result)
        return result

    enc.recenter = recording_recenter
    enc.terminal_enclosure = recording_terminal
    try:
        result = enc.exclude_ball(ball, k, r)
    finally:
        enc.recenter = original_recenter
        enc.terminal_enclosure = original_terminal
    return Trace(outer_balls, terminal_inputs, terminal_ranges, result)


def fold_fraction(point: FVec) -> FVec:
    return fvec([2 * min(width, max(-width, x)) - x for x, width in zip(point, CS)])


def radial_fraction(folded: FVec, size: Fraction, constant: FVec) -> tuple[FVec, bool]:
    denominator = max(squared_norm(folded), Fraction("1e-30"))
    gain = max(Fraction(1), size / denominator)
    return fvec([gain * x + c for x, c in zip(folded, constant)]), gain > 1


def exact_outer_checks(rng: random.Random) -> dict[str, int]:
    centers = [(Fraction("1.0084"), Fraction(".3"), Fraction(".5")),
               (Fraction("-1.0084"), Fraction("-.3"), Fraction(".5")),
               (Fraction(".8"), Fraction(".6"), Fraction(".3")), EYE]
    k = enc.Interval(enc.Interval.exact(Fraction(9, 8) - Fraction(1, 10000)).lo,
                     enc.Interval.exact(Fraction(9, 8) + Fraction(1, 10000)).hi)
    counts: Counter[str] = Counter()
    for center in centers:
        initial = enc.recenter(enc.vector(center), enc.Interval.exact(".03").hi)
        trace = capture_trace(initial, k, enc.ZERO)
        for sample in ball_points(initial, rng, 12):
            kval = sample_interval(k, rng)
            size = kval * RHO_SQUARED / (kval - 1) ** 2
            constant = (2 * CS[0], C_Y, C_Z)
            point = sample
            # Four stages retain small enough exact numerators for a cheap independent oracle.
            for index, target in enumerate(trace.outer_balls[:8]):
                if index % 2 == 0:
                    assert max(abs(x) for x in point) < 60
                    point = fold_fraction(point)
                else:
                    point, active = radial_fraction(point, size, constant)
                    counts["active_inversions" if active else "identity_radial_steps"] += 1
                ball_contains(target, point, "exact actual outer orbit")
                counts["exact_intermediate_ball_memberships"] += 1
    assert counts["active_inversions"] > 0 and counts["identity_radial_steps"] > 0
    return dict(counts)


def dec(value: Fraction) -> Decimal:
    return Decimal(value.numerator) / Decimal(value.denominator)


def terminal_decimal(point: DVec) -> Decimal:
    z = sorted([abs(v - dec(offset)) for v, offset in zip(point, OFF)], reverse=True)
    threshold = Decimal(1) / 3
    z[2] = threshold + abs(z[2] - threshold)
    count = 0
    while count < 5 and sum(v * v for v in z) < 100:
        z = sorted([abs(3 * v - 2 * dec(offset)) for v, offset in zip(z, MN)], reverse=True)
        threshold = dec(MN[2]) / 3
        z[2] = threshold + abs(z[2] - threshold)
        count += 1
    return (z[0] - dec(MN[0])) / 3**count


def decimal_ball_contains(ball: enc.Ball, point: DVec) -> None:
    distance_squared = sum((x - dec(rational(c))) ** 2 for x, c in zip(point, ball.center))
    radius_squared = dec(rational(ball.radius)) ** 2
    if distance_squared > radius_squared + DECIMAL_SQUARED_TOLERANCE:
        raise AssertionError("High-precision actual point outside propagated ball")


def general_orbit_checks(rng: random.Random) -> dict[str, int]:
    counts: Counter[str] = Counter()
    with localcontext() as context:
        context.prec = DECIMAL_PRECISION
        for case in range(12):
            center = EYE if case == 0 else fvec([
                v + Fraction(rng.randrange(-15, 16), 1000) for v in EYE])
            initial = enc.recenter(enc.vector(center), enc.Interval.exact(".0002").hi)
            k_center = K0 + Fraction(rng.randrange(-15, 16), 10000)
            r_center = R0 + Fraction(rng.randrange(0, 301), 10000)
            width = Fraction(1, 10**6)
            k = enc.Interval(enc.Interval.exact(k_center - width).lo,
                             enc.Interval.exact(k_center + width).hi)
            r = enc.Interval(enc.Interval.exact(r_center - width).lo,
                             enc.Interval.exact(r_center + width).hi)
            trace = capture_trace(initial, k, r)
            counts["accepted_ball_cases" if trace.exclusion.excluded else "inconclusive_ball_cases"] += 1
            if trace.exclusion.excluded:
                assert len(trace.outer_balls) == 24 and len(trace.terminal_ranges) == 2
            samples = ball_points(initial, rng, 12)
            for j, sample in enumerate(samples):
                kval = (rational(k.lo) if j == 0 else rational(k.hi) if j == 1 else
                        sample_interval(k, rng))
                rval = (rational(r.lo) if j == 2 else rational(r.hi) if j == 3 else
                        sample_interval(r, rng))
                kd, rd = dec(kval), dec(rval)
                rho = dec(RHO_SQUARED).sqrt()
                size = kd * dec(RHO_SQUARED) * (1 + rd * rd) / (kd - 1) ** 2
                constant = (2 * dec(CS[0]) - (kd + 1) * rho * rd / (kd - 1), dec(C_Y), dec(C_Z))
                point = dvec([dec(v) for v in sample])
                for index, target in enumerate(trace.outer_balls):
                    if index % 2 == 0:
                        assert max(abs(x) for x in point) < 60
                        point = dvec([2 * min(dec(a), max(-dec(a), x)) - x
                                      for x, a in zip(point, CS)])
                    else:
                        denominator = max(sum(x * x for x in point), Decimal("1e-30"))
                        gain = max(Decimal(1), size / denominator)
                        point = dvec([gain * x + c for x, c in zip(point, constant)])
                    decimal_ball_contains(target, point)
                    counts["decimal_intermediate_ball_memberships"] += 1
                    depth = (index + 1) // 2
                    if index % 2 == 1 and depth >= 11:
                        interval = trace.terminal_ranges[depth - 11]
                        value = terminal_decimal(point)
                        low, high = (dec(v) for v in bounds(interval))
                        if not low - DECIMAL_SQUARED_TOLERANCE <= value <= high + DECIMAL_SQUARED_TOLERANCE:
                            raise AssertionError("High-precision actual terminal value outside enclosure")
                        counts["decimal_actual_terminal_memberships"] += 1
    assert counts["accepted_ball_cases"] > 0 and counts["decimal_actual_terminal_memberships"] > 0
    return dict(counts)


def wall_rejection() -> dict[str, int | str | bool | list[float]]:
    """Construct an exact zero by eleven admissible inverses of an exact terminal wall."""
    kval = Fraction(9, 8)
    size = kval * RHO_SQUARED / (kval - 1) ** 2
    constant = (2 * CS[0], C_Y, C_Z)
    terminal_point = fvec([offset + z for offset, z in zip(OFF, (MN[0], MN[1] / 2, MN[2] / 2))])
    assert terminal_fraction(terminal_point) == (Fraction(0), 5)
    point = terminal_point
    for _ in range(11):
        shifted = fvec([x - c for x, c in zip(point, constant)])
        denominator = squared_norm(shifted)
        assert denominator > size
        pulled = fvec([size * x / denominator for x in shifted])
        assert all(abs(x) < width for x, width in zip(pulled, CS))
        assert Fraction("1e-30") < squared_norm(pulled) < size
        assert max(abs(x) for x in pulled) < 60
        returned, active = radial_fraction(fold_fraction(pulled), size, constant)
        assert active and returned == point
        point = pulled
    initial = enc.recenter(enc.vector(point), enc.Interval.exact("1e-12").hi)
    ball_contains(initial, point, "constructed exact wall witness")
    result = enc.exclude_ball(initial, enc.Interval.exact(kval), enc.ZERO)
    assert not result.excluded
    assert result.reason == "terminal_zero_not_excluded"
    assert result.terminal_ranges[0].lo <= 0 <= result.terminal_ranges[0].hi
    return {"exact_zero_witness": True, "zero_layer_depth": 11,
            "inner_iterations": 5, "verified_inverse_steps": 11,
            "largest_fraction_denominator_bits": max(x.denominator.bit_length() for x in point),
            "ball_radius_decimal": "1e-12", "point_display": [float(x) for x in point],
            "excluded": result.excluded, "reason": result.reason}


def budget_check() -> dict[str, bool]:
    eye = enc.vector(EYE)
    result = enc.verify_cell(enc.Cell(eye, eye, enc.Interval.exact(K0), enc.Interval.exact(R0)),
                             enc.Interval.exact(".0002").hi, 8, 22, 0)
    assert result["complete_exclusion"] is False
    assert result["unknown_or_unprocessed_leaves"] == 1
    try:
        enc.Ball((0, 0, 0), -1)
    except ValueError:
        pass
    else:
        raise AssertionError("Negative ball radius accepted")
    return {"zero_budget_rejected_unprocessed_cell": True, "negative_ball_radius_rejected": True}


class Report(TypedDict):
    all_passed: bool
    seed: int
    enclosure_sha256: str
    checks_sha256: str
    ellipse_spec_sha256: str
    primitive_checks: dict[str, int]
    exact_algebraic_chart_samples: int
    native_ellipse_checks: dict[str, int]
    exact_terminal_checks: dict[str, int]
    exact_segment_tube_samples: int
    exact_outer_checks: dict[str, int]
    general_orbit_checks: dict[str, int]
    wall_centered_rejection: dict[str, int | str | bool | list[float]]
    bookkeeping: dict[str, bool]
    decimal_precision: int
    decimal_comparison_tolerance: str
    seconds: float
    scope: str


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "evidence" / "morphology_enclosure_checks.json")
    args = parser.parse_args()
    started = time.monotonic()
    rng = random.Random(SEED)
    report: Report = {
        "all_passed": True, "seed": SEED,
        "enclosure_sha256": hashlib.sha256(Path(enc.__file__).read_bytes()).hexdigest(),
        "checks_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "ellipse_spec_sha256": hashlib.sha256(MOTION_SPEC.read_bytes()).hexdigest(),
        "primitive_checks": primitive_checks(rng),
        "exact_algebraic_chart_samples": parameter_checks(rng),
        "native_ellipse_checks": native_ellipse_checks(rng),
        "exact_terminal_checks": terminal_checks(rng),
        "exact_segment_tube_samples": segment_checks(rng),
        "exact_outer_checks": exact_outer_checks(rng),
        "general_orbit_checks": general_orbit_checks(rng),
        "wall_centered_rejection": wall_rejection(),
        "bookkeeping": budget_check(),
        "decimal_precision": DECIMAL_PRECISION,
        "decimal_comparison_tolerance": str(DECIMAL_SQUARED_TOLERANCE),
        "seconds": time.monotonic() - started,
        "scope": "Independent finite regression checks. Primitive ranges, chart size and algebraic Cx bounds, exact-spec ellipse bounding boxes and pruning, terminal values, segment coverage, selected outer steps and the constructed wall witness use exact rational arithmetic. General nonzero-r orbits use separate 160-digit Decimal evaluation with the stated tolerance. These checks do not prove the interval algorithm or certify IEEE shader computation.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
