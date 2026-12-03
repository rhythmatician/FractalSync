"""Continuous swept-camera exclusion for synchronized polynomial Bezier flights.

SPDX-License-Identifier: GPL-3.0-only
Offline research only. Curves have exact rational control coordinates and unit
weights; they are ordinary polynomial Bezier curves, not weighted rational
Bezier curves. Exact de Casteljau subdivision narrows camera and native-chart
curves over the same time interval. A convex ball containing every camera
control point contains the whole curve; adding the camera radius contains its
swept ball. Native control-coordinate hulls enclose k(t), r(t). The inherited
outward orbit calculation then checks a conservative product of these bounds.

This is conventional verification of an explicitly defined finite real model,
not a Lean proof of this program, an IEEE renderer certificate, a signed-distance
estimate, or a global topology theorem. Failure means unknown, never collision.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import time
from typing import TypeAlias

import morphology_enclosure as enc


JsonValue: TypeAlias = None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]
Point: TypeAlias = tuple[Fraction, ...]
SCHEMA = "pseudo-kleinian-flight/1"
HERE = Path(__file__).resolve().parent


def rational_text(value: Fraction) -> str:
    """Lossless text for both decimal and nonterminating rational coordinates."""
    return str(value)


@dataclass(frozen=True)
class BezierCurve:
    controls: tuple[Point, ...]

    def __post_init__(self) -> None:
        if not 1 <= len(self.controls) <= 6:
            raise ValueError("Bezier curves require 1..6 controls (degree 0..5)")
        dimension = len(self.controls[0])
        if dimension < 1 or any(len(p) != dimension for p in self.controls):
            raise ValueError("Bezier control dimensions must agree and be positive")
        if any(not isinstance(x, Fraction) for p in self.controls for x in p):
            raise TypeError("Bezier control coordinates must be exact Fractions")

    @property
    def degree(self) -> int:
        return len(self.controls) - 1

    @property
    def dimension(self) -> int:
        return len(self.controls[0])

    def evaluate(self, t: Fraction) -> Point:
        if not isinstance(t, Fraction) or not 0 <= t <= 1:
            raise ValueError("Bezier parameter must be an exact Fraction in [0,1]")
        row = self.controls
        while len(row) > 1:
            row = tuple(tuple((1 - t) * x + t * y for x, y in zip(a, b))
                        for a, b in zip(row, row[1:]))
        return row[0]

    def split_half(self) -> tuple[BezierCurve, BezierCurve]:
        """Exact restrictions B(t/2), B((1+t)/2), including their shared endpoint."""
        row = self.controls
        left, right = [row[0]], [row[-1]]
        while len(row) > 1:
            row = tuple(tuple((x + y) / 2 for x, y in zip(a, b))
                        for a, b in zip(row, row[1:]))
            left.append(row[0])
            right.append(row[-1])
        return BezierCurve(tuple(left)), BezierCurve(tuple(reversed(right)))

    def derivative(self, order: int = 1) -> BezierCurve:
        if isinstance(order, bool) or not isinstance(order, int) or order < 0:
            raise ValueError("Derivative order must be nonnegative")
        curve = self
        for _ in range(order):
            if curve.degree == 0:
                return BezierCurve((tuple(Fraction(0) for _ in range(self.dimension)),))
            curve = BezierCurve(tuple(tuple(curve.degree * (y - x)
                                            for x, y in zip(a, b))
                                      for a, b in zip(curve.controls, curve.controls[1:])))
        return curve

    def coordinate_bounds(self) -> tuple[enc.Interval, ...]:
        """Bernstein convex-hull bounds, converted outward only at this boundary."""
        return tuple(enc.Interval(enc.Interval.exact(min(p[j] for p in self.controls)).lo,
                                  enc.Interval.exact(max(p[j] for p in self.controls)).hi)
                     for j in range(self.dimension))


@dataclass(frozen=True)
class FlightSegment:
    name: str
    duration: Fraction
    position: BezierCurve
    native: BezierCurve

    def __post_init__(self) -> None:
        if not isinstance(self.duration, Fraction) or self.duration <= 0:
            raise ValueError("Segment duration must be an exact positive Fraction")
        if self.position.dimension != 3 or self.native.dimension != 2:
            raise ValueError("Position controls need x,y,z; native controls need k,r")


@dataclass(frozen=True)
class FlightSpec:
    segments: tuple[FlightSegment, ...]
    camera_radius: Fraction

    def __post_init__(self) -> None:
        if not self.segments:
            raise ValueError("A flight needs at least one segment")
        if not isinstance(self.camera_radius, Fraction) or self.camera_radius < 0:
            raise ValueError("Camera radius must be an exact nonnegative Fraction")
        for before, after in zip(self.segments, self.segments[1:]):
            if before.position.controls[-1] != after.position.controls[0]:
                raise ValueError("Adjacent position segments must meet exactly (C0)")
            if before.native.controls[-1] != after.native.controls[0]:
                raise ValueError("Adjacent native segments must meet exactly (C0)")

    @property
    def duration(self) -> Fraction:
        return sum((s.duration for s in self.segments), Fraction(0))


def object_dict(value: JsonValue, label: str) -> dict[str, JsonValue]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def rational(value: JsonValue, label: str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError(f"{label} must be an integer, decimal, or rational string")
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError(f"{label} must be a finite rational number") from error


def parse_curve(value: JsonValue, dimension: int, label: str) -> BezierCurve:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list of control points")
    controls: list[Point] = []
    for i, point in enumerate(value):
        if not isinstance(point, list) or len(point) != dimension:
            raise ValueError(f"{label}[{i}] must have {dimension} coordinates")
        controls.append(tuple(rational(x, f"{label}[{i}][{j}]")
                              for j, x in enumerate(point)))
    return BezierCurve(tuple(controls))


def reject_constant(value: str) -> None:
    raise ValueError(f"Nonfinite JSON constant {value} is not permitted")


def unique_object(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    result: dict[str, JsonValue] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field {key!r}")
        result[key] = value
    return result


def parse_spec_text(text: str) -> FlightSpec:
    raw: JsonValue = json.loads(text, parse_float=str, parse_constant=reject_constant,
                                object_pairs_hook=unique_object)
    data = object_dict(raw, "Flight specification")
    if data.get("schema") != SCHEMA:
        raise ValueError(f"Flight schema must be {SCHEMA!r}")
    rows = data.get("segments")
    if not isinstance(rows, list):
        raise ValueError("segments must be a list")
    segments: list[FlightSegment] = []
    for i, row in enumerate(rows):
        segment = object_dict(row, f"segments[{i}]")
        name = segment.get("name", f"segment_{i}")
        if not isinstance(name, str):
            raise ValueError("Segment name must be a string")
        segments.append(FlightSegment(
            name, rational(segment.get("duration"), f"segments[{i}].duration"),
            parse_curve(segment.get("position_controls"), 3, f"segments[{i}].position_controls"),
            parse_curve(segment.get("native_controls"), 2, f"segments[{i}].native_controls")))
    return FlightSpec(tuple(segments), rational(data.get("camera_radius"), "camera_radius"))


def load_spec(path: Path) -> FlightSpec:
    return parse_spec_text(path.read_text())


def control_ball(curve: BezierCurve, camera_radius: int) -> enc.Ball:
    """Ball containing the complete Bezier curve plus the whole camera sphere.

    The center is a dyadic rounding of the coordinate-hull midpoint. Every
    control-point distance is recomputed from that stored center with outward
    intervals, so no center-rounding error is lost. Convexity of the Euclidean
    ball and nonnegative Bernstein weights establish whole-curve containment.
    """
    if curve.dimension != 3 or camera_radius < 0:
        raise ValueError("Need a 3D curve and nonnegative encoded camera radius")
    midpoint = tuple((min(p[j] for p in curve.controls) +
                      max(p[j] for p in curve.controls)) / 2 for j in range(3))
    centers = tuple(enc.Interval.exact(x).midpoint() for x in midpoint)
    center: enc.Center = centers[0], centers[1], centers[2]
    furthest = max(enc.norm([enc.Interval.exact(x) - enc.Interval.point(c)
                             for x, c in zip(point, center)]).hi
                   for point in curve.controls)
    return enc.Ball(center, furthest + camera_radius)


@dataclass(frozen=True)
class TimeCell:
    position: BezierCurve
    native: BezierCurve
    index: int = 0
    depth: int = 0

    @property
    def left(self) -> Fraction:
        return Fraction(self.index, 1 << self.depth)

    @property
    def right(self) -> Fraction:
        return Fraction(self.index + 1, 1 << self.depth)

    def split(self) -> tuple[TimeCell, TimeCell]:
        p_left, p_right = self.position.split_half()
        n_left, n_right = self.native.split_half()
        return (TimeCell(p_left, n_left, 2 * self.index, self.depth + 1),
                TimeCell(p_right, n_right, 2 * self.index + 1, self.depth + 1))


def encoded_interval(value: enc.Interval) -> list[JsonValue]:
    return [str(value.lo), str(value.hi)]


def leaf_record(cell: TimeCell, ball: enc.Ball, k: enc.Interval, r: enc.Interval,
                result: enc.Exclusion) -> dict[str, JsonValue]:
    terminals: list[JsonValue] = [encoded_interval(v) for v in result.terminal_ranges]
    return {"time_left": rational_text(cell.left), "time_right": rational_text(cell.right),
            "depth": cell.depth, "ball_center_encoded": [str(v) for v in ball.center],
            "ball_radius_encoded": str(ball.radius), "k_interval_encoded": encoded_interval(k),
            "r_interval_encoded": encoded_interval(r), "terminal_ranges_encoded": terminals,
            "layer_signs": list(result.layer_signs),
            "minimum_folded_norm_encoded": str(result.minimum_folded_norm),
            "maximum_outer_coordinate_encoded": str(result.maximum_coordinate)}


def verify_segment(segment: FlightSegment, radius: Fraction, max_depth: int,
                   limit: int, record_leaves: bool = False) -> dict[str, JsonValue]:
    if radius < 0 or max_depth < 0 or limit < 0:
        raise ValueError("Radius, subdivision depth, and evaluation budget must be nonnegative")
    camera_radius = enc.Interval.exact(radius).hi
    pending = [TimeCell(segment.position, segment.native)]
    accepted = evaluated = subdivisions = largest_depth = 0
    accepted_measure = Fraction(0)
    leaves: list[JsonValue] = []
    first_unknown: JsonValue = None
    failed_leaf = 0
    minimum_terminal_margin: int | None = None
    largest_initial_radius = 0
    while pending and evaluated < limit:
        cell = pending.pop()
        ball = control_ball(cell.position, camera_radius)
        native_bounds = cell.native.coordinate_bounds()
        k, r = native_bounds[0], native_bounds[1]
        evaluated += 1
        largest_depth = max(largest_depth, cell.depth)
        largest_initial_radius = max(largest_initial_radius, ball.radius)
        result: enc.Exclusion | None = None
        if k.lo <= enc.UNIT:
            reason = "native_k_not_strictly_above_one"
        else:
            result = enc.exclude_ball(ball, k, r)
            reason = result.reason
        if result is not None and result.excluded:
            accepted += 1
            accepted_measure += cell.right - cell.left
            margin = min(min(abs(v.lo), abs(v.hi)) for v in result.terminal_ranges)
            minimum_terminal_margin = (margin if minimum_terminal_margin is None
                                       else min(margin, minimum_terminal_margin))
            if record_leaves:
                leaves.append(leaf_record(cell, ball, k, r, result))
            continue
        if cell.depth < max_depth:
            left, right = cell.split()
            pending.extend([right, left])
            subdivisions += 1
            continue
        failed_leaf = 1
        first_unknown = {"time_left": rational_text(cell.left),
                         "time_right": rational_text(cell.right), "reason": reason,
                         "k_interval_encoded": encoded_interval(k),
                         "r_interval_encoded": encoded_interval(r)}
        break
    if first_unknown is None and pending:
        cell = pending[-1]
        first_unknown = {"time_left": rational_text(cell.left),
                         "time_right": rational_text(cell.right), "reason": "evaluation_budget"}
    unknown = failed_leaf + len(pending)
    complete = unknown == 0 and accepted_measure == 1
    report: dict[str, JsonValue] = {
        "name": segment.name, "duration": rational_text(segment.duration),
        "position_degree": segment.position.degree, "native_degree": segment.native.degree,
        "complete_exclusion": complete, "evaluated_cells": evaluated,
        "accepted_leaves": accepted, "subdivisions": subdivisions,
        "maximum_subdivision_depth": largest_depth,
        "accepted_time_measure": rational_text(accepted_measure),
        "unknown_or_unprocessed_leaves": unknown, "first_unknown": first_unknown,
        "largest_initial_ball_radius_encoded": str(largest_initial_radius),
        "minimum_accepted_terminal_margin_encoded": (None if minimum_terminal_margin is None
                                                        else str(minimum_terminal_margin)),
        "terminal_margin_scope": "Unnormalized terminal-field margin, not a distance or clearance",
    }
    if record_leaves:
        report["accepted_leaf_enclosures"] = leaves
    return report


def time_derivative(segment: FlightSegment, curve: BezierCurve,
                    endpoint: int, order: int) -> Point:
    return tuple(x / segment.duration**order
                 for x in curve.derivative(order).evaluate(Fraction(endpoint)))


def continuity_report(spec: FlightSpec) -> list[JsonValue]:
    joins: list[JsonValue] = []
    for i, (a, b) in enumerate(zip(spec.segments, spec.segments[1:])):
        position_c1 = (time_derivative(a, a.position, 1, 1) ==
                       time_derivative(b, b.position, 0, 1))
        native_c1 = (time_derivative(a, a.native, 1, 1) ==
                     time_derivative(b, b.native, 0, 1))
        joins.append({"after_segment": i, "position_c0": True, "native_c0": True,
                      "position_c1_in_time": position_c1,
                      "position_c2_in_time": position_c1 and
                                             time_derivative(a, a.position, 1, 2) ==
                                             time_derivative(b, b.position, 0, 2),
                      "native_c1_in_time": native_c1,
                      "native_c2_in_time": native_c1 and
                                           time_derivative(a, a.native, 1, 2) ==
                                           time_derivative(b, b.native, 0, 2)})
    return joins


def verify_flight(spec: FlightSpec, radius: Fraction | None = None, max_depth: int = 24,
                  limit: int = 50000, record_leaves: bool = False) -> dict[str, JsonValue]:
    radius = spec.camera_radius if radius is None else radius
    if radius < 0 or max_depth < 0 or limit < 0:
        raise ValueError("Radius, subdivision depth, and evaluation budget must be nonnegative")
    started = time.monotonic()
    segments: list[JsonValue] = []
    complete = True
    for segment in spec.segments:
        result = verify_segment(segment, radius, max_depth, limit, record_leaves)
        segments.append(result)
        complete = complete and result["complete_exclusion"] is True
    return {"camera_radius": rational_text(radius), "duration": rational_text(spec.duration),
            "complete_exclusion": complete, "max_subdivision_depth": max_depth,
            "field_evaluations_per_segment": limit, "segments": segments,
            "seconds": time.monotonic() - started,
            "scope": "At each exact time, the entire closed camera ball avoids both finite zero sets; camera and native parameters follow the specified synchronized curves"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--radius", action="append", default=[],
                        help="Exact decimal/rational camera radius; repeat for a sweep")
    parser.add_argument("--max-depth", type=int, default=24)
    parser.add_argument("--limit", type=int, default=50000, help="Evaluations per segment and radius")
    parser.add_argument("--leaves", action="store_true", help="Retain every accepted leaf enclosure")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        spec = load_spec(args.spec)
        radii = [Fraction(r) for r in args.radius] if args.radius else [spec.camera_radius]
        if min(radii) < 0 or args.max_depth < 0 or args.limit < 0:
            raise ValueError("Radius, depth, and limit must be nonnegative")
    except (ValueError, ZeroDivisionError) as error:
        parser.error(str(error))
    runs: list[JsonValue] = []
    all_complete = True
    for radius in radii:
        result = verify_flight(spec, radius, args.max_depth, args.limit, args.leaves)
        runs.append(result)
        all_complete = all_complete and result["complete_exclusion"] is True
        print(json.dumps({"radius": rational_text(radius),
                          "complete_exclusion": result["complete_exclusion"],
                          "seconds": result["seconds"]}), flush=True)
    report: dict[str, JsonValue] = {
        "schema": "pseudo-kleinian-flight-enclosure/1", "bits": enc.BITS,
        "model": "Fixed decimal pseudo-Kleinian/Menger constants from morphology_enclosure.py; 12 outer stages, depth-11/12 zero-offset union, original finite stopping guards",
        "method": "Exact rational de Casteljau time subdivision; convex-hull camera ball and native parameter intervals; inherited outward dyadic orbit enclosures",
        "specification_sha256": sha256(args.spec), "flight_enclosure_sha256": sha256(Path(__file__)),
        "orbit_enclosure_sha256": sha256(Path(enc.__file__)),
        "continuity_at_joins": continuity_report(spec), "runs": runs,
        "trust_boundary": "Conventional enclosure algorithm, not Lean-verified code, an IEEE shader certificate, a conservative ray-march step, a solid-occupancy model, or a global topology result. Orientation and rendering metadata are outside the collision claim. Unknown is not collision.",
    }
    output = args.output or args.spec.with_name(args.spec.stem + "_enclosure.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not all_complete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
