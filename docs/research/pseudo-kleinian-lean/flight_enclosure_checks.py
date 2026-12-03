"""Independent exact-rational regression checks for the Bezier flight encloser.

SPDX-License-Identifier: GPL-3.0-only
Direct Bernstein evaluation is independent of the encloser's de Casteljau
implementation. Exact squared-distance comparisons check tube containment.
These finite checks exercise the implementation; they do not prove its
universal bounds or certify shader arithmetic.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import json
from math import comb
from pathlib import Path
import random
import time

import flight_enclosure as flight
import morphology_enclosure as enc
import morphology_enclosure_checks as reference


SEED = 283371


def bernstein(controls: tuple[flight.Point, ...], t: Fraction) -> flight.Point:
    degree = len(controls) - 1
    weights = tuple(Fraction(comb(degree, i)) * t**i * (1 - t)**(degree - i)
                    for i in range(degree + 1))
    assert sum(weights, Fraction(0)) == 1 and min(weights) >= 0
    return tuple(sum((weight * point[j] for weight, point in zip(weights, controls)),
                     Fraction(0)) for j in range(len(controls[0])))


def ball_contains(ball: enc.Ball, point: flight.Point) -> None:
    distance_squared = sum(((x - Fraction(c, enc.UNIT))**2
                            for x, c in zip(point, ball.center)), Fraction(0))
    assert distance_squared <= Fraction(ball.radius, enc.UNIT)**2


def curve_checks(rng: random.Random) -> dict[str, int]:
    counts: Counter[str] = Counter()
    parameters = [Fraction(0), Fraction(1), Fraction(1, 2), Fraction(1, 3)]
    parameters += [Fraction(rng.randrange(1025), 1024) for _ in range(8)]
    directions = [(Fraction(0), Fraction(0), Fraction(0)),
                  (Fraction(1), Fraction(0), Fraction(0)),
                  (Fraction(-1), Fraction(0), Fraction(0)),
                  (Fraction(0), Fraction(1), Fraction(0)),
                  (Fraction(0), Fraction(0), Fraction(1)),
                  (Fraction(3, 5), Fraction(4, 5), Fraction(0)),
                  (Fraction(-2, 3), Fraction(1, 3), Fraction(2, 3))]
    for degree in range(6):
        for dimension in (2, 3):
            controls = tuple(tuple(Fraction(rng.randrange(-1000, 1001),
                                             rng.randrange(1, 100))
                                   for _ in range(dimension)) for _ in range(degree + 1))
            curve = flight.BezierCurve(controls)
            left, right = curve.split_half()
            assert left.controls[-1] == right.controls[0] == bernstein(controls, Fraction(1, 2))
            bounds = curve.coordinate_bounds()
            for t in parameters:
                point = bernstein(controls, t)
                assert curve.evaluate(t) == point
                assert left.evaluate(t) == bernstein(controls, t / 2)
                assert right.evaluate(t) == bernstein(controls, (1 + t) / 2)
                counts["bernstein_and_split_identities"] += 3
                for value, interval in zip(point, bounds):
                    assert Fraction(interval.lo, enc.UNIT) <= value <= Fraction(interval.hi, enc.UNIT)
                    counts["exact_coordinate_hull_containment"] += 1
            if dimension == 3:
                radius = Fraction(1, 7000)
                ball = flight.control_ball(curve, enc.Interval.exact(radius).hi)
                for point in controls:
                    ball_contains(ball, point)
                    counts["control_points_in_ball"] += 1
                for t in parameters:
                    point = bernstein(controls, t)
                    for direction in directions:
                        ball_contains(ball, tuple(x + radius * v for x, v in zip(point, direction)))
                        counts["exact_sampled_swept_ball_containment"] += 1
    # Coincident endpoints cannot stand in for the complete bowed cubic.
    bowed = flight.BezierCurve(tuple(tuple(Fraction(v) for v in point)
                                     for point in [(0, 0, 0), (2, 3, 0), (2, 3, 0), (0, 0, 0)]))
    midpoint = bernstein(bowed.controls, Fraction(1, 2))
    assert midpoint != bowed.controls[0]
    ball_contains(flight.control_ball(bowed, 0), midpoint)
    counts["coincident_endpoint_bowed_curve"] = 1
    return dict(counts)


def synchronized_subdivision_checks() -> dict[str, int]:
    position = flight.BezierCurve(tuple(tuple(Fraction(x) for x in p) for p in
                                        [(0, 0, 0), (1, 2, 0), (2, 1, 3), (3, 0, 1)]))
    native = flight.BezierCurve(tuple((Fraction(9, 8) + Fraction(i, 1000), Fraction(i * i, 100))
                                      for i in range(6)))
    cells = [flight.TimeCell(position, native)]
    for _ in range(5):
        cells = [child for cell in cells for child in cell.split()]
    assert len(cells) == 32
    assert cells[0].left == 0 and cells[-1].right == 1
    for a, b in zip(cells, cells[1:]):
        assert a.right == b.left
        assert a.position.controls[-1] == b.position.controls[0]
        assert a.native.controls[-1] == b.native.controls[0]
    count = 0
    for cell in cells:
        for local in (Fraction(0), Fraction(1, 7), Fraction(1, 2), Fraction(1)):
            global_time = cell.left + local * (cell.right - cell.left)
            assert cell.position.evaluate(local) == bernstein(position.controls, global_time)
            assert cell.native.evaluate(local) == bernstein(native.controls, global_time)
            count += 2
    return {"full_binary_partition_cells": len(cells),
            "exact_synchronized_curve_identities": count,
            "shared_closed_interval_boundaries": len(cells) - 1}


def fixture_text() -> str:
    return '{"schema":"pseudo-kleinian-flight/1","camera_radius":".0002","segments":[{"name":"eye","duration":"8","position_controls":[["1.9948712915038336",".1436340554860071",".9657207673063857"]],"native_controls":[["1.1268922430225832",".022578768943496443"]]}]}'


def rejects(text: str) -> None:
    try:
        flight.parse_spec_text(text)
    except (ValueError, TypeError):
        return
    raise AssertionError("Invalid flight specification was accepted")


def parsing_and_continuity_checks() -> dict[str, int]:
    source = fixture_text()
    spec = flight.parse_spec_text(source)
    assert spec.duration == 8 and spec.camera_radius == Fraction(1, 5000)
    numeric = source.replace('"1.9948712915038336"', '1.9948712915038336')
    assert flight.parse_spec_text(numeric) == spec
    rational = source.replace('".0002"', '"1/5000"')
    assert flight.parse_spec_text(rational) == spec
    invalid = [source.replace('".0002"', '"-.0002"'),
               source.replace('".0002"', 'NaN'),
               source.replace('".0002"', 'Infinity'),
               source.replace('".0002"', 'true'),
               source.replace('".0002"', '"1/0"'),
               source.replace('"duration":"8"', '"duration":"0"'),
               source.replace('"name":"eye"', '"name":"eye","name":"duplicate"'),
               source.replace('"position_controls"', '"wrong_position_key"')]
    for text in invalid:
        rejects(text)
    constant_native = spec.segments[0].native
    def line(a: int, b: int) -> flight.BezierCurve:
        return flight.BezierCurve(((Fraction(a), Fraction(0), Fraction(0)),
                                  (Fraction(b), Fraction(0), Fraction(0))))
    first = flight.FlightSegment("a", Fraction(1), line(0, 1), constant_native)
    second = flight.FlightSegment("b", Fraction(2), line(1, 3), constant_native)
    smooth = flight.continuity_report(flight.FlightSpec((first, second), Fraction(0)))
    assert isinstance(smooth[0], dict)
    assert smooth[0]["position_c1_in_time"] is True
    assert smooth[0]["position_c2_in_time"] is True
    unequal_speed = flight.FlightSegment("c", Fraction(1), line(1, 3), constant_native)
    rough = flight.continuity_report(flight.FlightSpec((first, unequal_speed), Fraction(0)))
    assert isinstance(rough[0], dict)
    assert rough[0]["position_c1_in_time"] is False
    assert rough[0]["position_c2_in_time"] is False
    try:
        flight.FlightSpec((first, flight.FlightSegment("bad", Fraction(1), line(2, 3),
                                                      constant_native)), Fraction(0))
    except ValueError:
        pass
    else:
        raise AssertionError("A discontinuous position join was accepted")
    # The quintic repeated-endpoint construction has zero velocity/acceleration
    # at both endpoints, independently of its nonzero displacement.
    quintic = flight.BezierCurve(tuple([(Fraction(0), Fraction(0), Fraction(0))] * 3 +
                                       [(Fraction(1), Fraction(2), Fraction(3))] * 3))
    for endpoint in (Fraction(0), Fraction(1)):
        assert quintic.derivative().evaluate(endpoint) == (0, 0, 0)
        assert quintic.derivative(2).evaluate(endpoint) == (0, 0, 0)
    return {"exact_decimal_and_rational_parses": 3, "invalid_inputs_rejected": len(invalid),
            "physical_time_join_checks": 4, "discontinuous_join_rejected": 1,
            "quintic_stationary_endpoint_derivatives": 4}


def exact_wall_point() -> reference.FVec:
    """Use the independently derived exact wall construction, with rational inverses."""
    k = Fraction(9, 8)
    size = k * reference.RHO_SQUARED / (k - 1)**2
    constant = (2 * reference.CS[0], reference.C_Y, reference.C_Z)
    point = reference.fvec([offset + z for offset, z in zip(reference.OFF,
                              (reference.MN[0], reference.MN[1] / 2, reference.MN[2] / 2))])
    assert reference.terminal_fraction(point) == (0, 5)
    for _ in range(11):
        shifted = reference.fvec([x - c for x, c in zip(point, constant)])
        denominator = reference.squared_norm(shifted)
        pulled = reference.fvec([size * x / denominator for x in shifted])
        returned, active = reference.radial_fraction(reference.fold_fraction(pulled), size, constant)
        assert active and returned == point
        assert max(abs(x) for x in pulled) < 60
        point = pulled
    return point


def acceptance_and_failure_checks() -> dict[str, flight.JsonValue]:
    spec = flight.parse_spec_text(fixture_text())
    safe = flight.verify_flight(spec, max_depth=8, limit=100, record_leaves=True)
    assert safe["complete_exclusion"] is True
    zero_budget = flight.verify_flight(spec, max_depth=8, limit=0)
    assert zero_budget["complete_exclusion"] is False
    point = exact_wall_point()
    wall = flight.FlightSegment("exact_wall", Fraction(1), flight.BezierCurve((point,)),
                                flight.BezierCurve(((Fraction(9, 8), Fraction(0)),)))
    wall_spec = flight.FlightSpec((wall,), Fraction(0))
    rejected = flight.verify_flight(wall_spec, max_depth=2, limit=16)
    assert rejected["complete_exclusion"] is False
    rejected_segments = rejected["segments"]
    assert isinstance(rejected_segments, list) and isinstance(rejected_segments[0], dict)
    first_unknown = rejected_segments[0]["first_unknown"]
    assert isinstance(first_unknown, dict)
    assert first_unknown["reason"] == "terminal_zero_not_excluded"
    invalid_k = flight.FlightSegment("k_boundary", Fraction(1), spec.segments[0].position,
                                     flight.BezierCurve(((Fraction(1), Fraction(0)),)))
    domain = flight.verify_flight(flight.FlightSpec((invalid_k,), Fraction(0)), max_depth=1, limit=4)
    assert domain["complete_exclusion"] is False
    # A safe cell accepted once at depth zero should cover the complete time interval.
    safe_segments = safe["segments"]
    assert isinstance(safe_segments, list) and isinstance(safe_segments[0], dict)
    assert safe_segments[0]["accepted_time_measure"] == "1"
    assert safe_segments[0]["unknown_or_unprocessed_leaves"] == 0
    return {"known_eye_ball_accepted": True, "zero_budget_is_unknown": True,
            "exact_depth_11_wall_is_unknown": True, "k_equal_one_is_unknown": True,
            "closed_time_interval_covered": True,
            "wall_fraction_denominator_bits": max(x.denominator.bit_length() for x in point)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=flight.HERE / "evidence" / "flight_enclosure_checks.json")
    args = parser.parse_args()
    started = time.monotonic()
    report = {"all_passed": True, "seed": SEED,
              "flight_enclosure_sha256": flight.sha256(Path(flight.__file__)),
              "orbit_enclosure_sha256": flight.sha256(Path(enc.__file__)),
              "checks_sha256": flight.sha256(Path(__file__)),
              "reference_checks_sha256": flight.sha256(Path(reference.__file__)),
              "curves": curve_checks(random.Random(SEED)),
              "synchronized_subdivision": synchronized_subdivision_checks(),
              "parsing_and_continuity": parsing_and_continuity_checks(),
              "acceptance_and_failure": acceptance_and_failure_checks(),
              "scope": "Finite independent exact-rational regression checks, not a proof of the enclosure program or an IEEE shader certificate"}
    report["seconds"] = time.monotonic() - started
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
