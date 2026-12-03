"""Exact-real wall intersection for the frozen-morphology flight control.

SPDX-License-Identifier: GPL-3.0-only
The numerical probe selects a short rational segment, but does not establish
the result. Outward intervals prove opposite terminal signs at its endpoints,
exclude outer bailout/floor guards throughout the segment, and prove that the
inner stopping count is constant throughout it. All fixed-count maps are
continuous (including clamp, max, abs, sorting, and reflection interfaces).
The intermediate value theorem then supplies an actual depth-11 zero. Exact
squared-distance comparisons place the whole bracket inside the camera ball.

This is a conventional interval/continuity argument for the same finite real
model as flight_enclosure, not a Lean proof, an IEEE shader certificate, an
assertion of a visible collision, or an optimal camera-clearance calculation.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import time

import flight_enclosure as flight
import morphology_enclosure as enc
import morphology_enclosure_checks as reference


class InconclusiveError(ValueError):
    """A requested bound did not establish the intersection claim."""


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise InconclusiveError(reason)


def point(values: flight.JsonValue, label: str) -> flight.Point:
    if not isinstance(values, list) or len(values) != 3:
        raise ValueError(f"{label} must contain three coordinates")
    return tuple(flight.rational(v, label) for v in values)


def encoded_point(values: flight.Point) -> list[flight.JsonValue]:
    return [str(x) for x in values]


def fixed_terminal_count(ball: enc.Ball) -> tuple[int, list[flight.JsonValue]]:
    """Prove one common stop count on the complete input ball.

    The recurrence is exactly the terminal preprocessing and nonexpansive-ball
    propagation used by morphology_enclosure. Strict guard separation excludes
    the stopped-field discontinuity, without requiring fixed sorting branches.
    """
    values = enc.interval_vector([x - o for x, o in zip(ball.point_intervals(), enc.OFFSET)])
    x, y, z = enc.sort_abs(values)
    ball = enc.recenter((x, y, enc.reflected_minimum(z, enc.ONE / enc.THREE)), ball.radius)
    guards: list[flight.JsonValue] = []
    for count in range(6):
        bounds = ball.norm_bounds()
        if count == 5:
            outcome = "stop_at_fixed_iteration_cap"
        elif bounds.hi < 10 * enc.UNIT:
            outcome = "all_continue_strictly_below_guard"
        elif bounds.lo > 10 * enc.UNIT:
            outcome = "all_stop_strictly_above_guard"
        else:
            raise InconclusiveError(f"Inner stop guard not uniformly excluded at count {count}")
        guards.append({"count": count, "norm_interval_encoded": flight.encoded_interval(bounds),
                       "norm_interval_display": bounds.floats(), "outcome": outcome})
        if outcome != "all_continue_strictly_below_guard":
            return count, guards
        values = enc.interval_vector([enc.THREE * (v - o) + o
                                      for v, o in zip(ball.point_intervals(), enc.MENGER_OFFSET)])
        x, y, z = enc.sort_abs(values)
        ball = enc.recenter((x, y, enc.reflected_minimum(z, enc.MENGER_OFFSET[2] / enc.THREE)),
                            3 * ball.radius)
    raise AssertionError("The fixed terminal cap must stop the recurrence")


def establish(spec: flight.FlightSpec, probes: dict[str, flight.JsonValue],
              half_width: Fraction) -> dict[str, flight.JsonValue]:
    require(len(spec.segments) == 1, "This bounded witness expects one flight segment")
    require(half_width > 0, "Radial half-width must be positive")
    records = probes.get("records")
    require(isinstance(records, list), "Probe records missing")
    assert isinstance(records, list)
    matching = [r for r in records if isinstance(r, dict) and
                r.get("name") == "near_original_opening" and r.get("control") == "static"]
    require(len(matching) == 1, "Need exactly one near-original static-control record")
    record = flight.object_dict(matching[0], "Static-control record")
    failure = flight.object_dict(record.get("first_failure"), "First numerical failure")
    numerical = flight.object_dict(record.get("numerical_radial_zero"), "Numerical root proposal")
    t = flight.rational(failure.get("time_fraction"), "Witness time")
    q = flight.rational(numerical.get("radial_fraction"), "Proposed radial fraction")
    require(0 <= t <= 1, "Witness time must be in [0,1]")
    segment = spec.segments[0]
    center = segment.position.evaluate(t)
    sample = point(failure.get("sample_point"), "Numerical sphere sample")
    displacement = tuple(x - c for x, c in zip(sample, center))
    brackets = tuple(tuple(c + (q + offset) * v for c, v in zip(center, displacement))
                     for offset in (-half_width, half_width))
    distances_squared = tuple(sum(((x - c)**2 for x, c in zip(p, center)), Fraction(0))
                              for p in brackets)
    require(max(distances_squared) < spec.camera_radius**2,
            "The bracket endpoints are not strictly inside the specified camera ball")

    native = segment.native.controls[0]
    k, r = enc.Interval.exact(native[0]), enc.Interval.exact(native[1])
    endpoint_results = [enc.exclude_ball(enc.recenter(enc.vector(p), 0), k, r) for p in brackets]
    require(all(len(result.terminal_ranges) >= 1 for result in endpoint_results),
            "An endpoint did not reach the depth-11 terminal field")
    signs = tuple(result.layer_signs[0] for result in endpoint_results)
    require(signs in ((1, -1), (-1, 1)), "Endpoint intervals do not establish opposite signs")

    bracket_ball = enc.segment_ball(enc.vector(brackets[0]), enc.vector(brackets[1]), 0)
    # The existing test observer temporarily wraps and restores the actual
    # encloser's functions in this single-process run. Its source hash is saved.
    trace = reference.capture_trace(bracket_ball, k, r)
    require(len(trace.terminal_inputs) >= 1,
            "Whole-bracket outer guards do not establish arrival at depth 11")
    require(trace.exclusion.maximum_coordinate < 60 * enc.UNIT,
            "Whole-bracket outer bailout exclusion failed")
    require(trace.exclusion.minimum_folded_norm > 0 and
            enc.Interval.point(trace.exclusion.minimum_folded_norm).square().lo > enc.FLOOR.hi,
            "Whole-bracket inversion floor exclusion failed")
    count, guards = fixed_terminal_count(trace.terminal_inputs[0])
    distance_bounds = [enc.Interval.exact(value).sqrt() for value in distances_squared]
    endpoints: list[flight.JsonValue] = []
    for p, result, d2, distance in zip(brackets, endpoint_results, distances_squared, distance_bounds):
        endpoints.append({"world_point_exact": encoded_point(p), "world_point_display": [float(x) for x in p],
                          "depth_11_terminal_interval_encoded": flight.encoded_interval(result.terminal_ranges[0]),
                          "depth_11_terminal_interval_display": result.terminal_ranges[0].floats(),
                          "terminal_sign": result.layer_signs[0],
                          "distance_squared_exact": str(d2),
                          "distance_interval_encoded": flight.encoded_interval(distance),
                          "distance_interval_display": distance.floats()})
    return {
        "intersection_established": True,
        "exact_time_fraction": str(t), "exact_time_seconds": str(t * segment.duration),
        "camera_center_exact": encoded_point(center), "camera_radius_exact": str(spec.camera_radius),
        "native_held_at_exact": encoded_point(native),
        "proposed_radial_fraction_exact": str(q), "radial_bracket_half_width_exact": str(half_width),
        "radial_bracket_exact": [str(q - half_width), str(q + half_width)],
        "bracket_endpoints": endpoints, "common_inner_stopping_count": count,
        "whole_bracket_inner_guards": guards,
        "whole_bracket_minimum_folded_norm_encoded": str(trace.exclusion.minimum_folded_norm),
        "whole_bracket_maximum_outer_coordinate_encoded": str(trace.exclusion.maximum_coordinate),
        "strict_squared_camera_radius_margin_exact": str(spec.camera_radius**2 - max(distances_squared)),
        "argument": "Both endpoints, hence their complete straight segment by convexity, lie strictly inside the exact camera ball. Outward terminal intervals have opposite signs. Outer floor and bailout guards are excluded over the complete bracket, and the inner stop count is constant, so the actual depth-11 field is continuous there. Positive outer normalization preserves signs. The intermediate value theorem supplies a depth-11 zero inside this camera ball for the static native parameters.",
        "limitation": "This establishes one static-world surface intersection with the finite-radius camera. It does not say the point-camera center collides, measure maximum clearance, prove the morph is uniquely necessary, or certify a visible shader collision.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--probes", type=Path,
                        default=flight.HERE / "evidence" / "flight_candidates_probes.json")
    parser.add_argument("--half-width", default="1e-6")
    parser.add_argument("--output", type=Path,
                        default=flight.HERE / "evidence" / "flight_static_control.json")
    args = parser.parse_args()
    started = time.monotonic()
    spec = flight.load_spec(args.spec)
    raw: flight.JsonValue = json.loads(args.probes.read_text(), parse_float=str,
                                       parse_constant=flight.reject_constant,
                                       object_pairs_hook=flight.unique_object)
    probes = flight.object_dict(raw, "Numerical probe report")
    try:
        result = establish(spec, probes, Fraction(args.half_width))
    except InconclusiveError as error:
        result = {"intersection_established": False, "unknown_reason": str(error)}
    report: dict[str, flight.JsonValue] = {
        "schema": "pseudo-kleinian-static-flight-control/1", "bits": enc.BITS,
        "specification_sha256": flight.sha256(args.spec),
        "probes_sha256": flight.sha256(args.probes),
        "static_control_sha256": flight.sha256(Path(__file__)),
        "flight_enclosure_sha256": flight.sha256(Path(flight.__file__)),
        "orbit_enclosure_sha256": flight.sha256(Path(enc.__file__)),
        "trace_observer_sha256": flight.sha256(Path(reference.__file__)),
        "result": result, "seconds": time.monotonic() - started,
        "trust_boundary": "Conventional exact-real interval and continuity argument; neither a Lean proof of the program nor a shader floating-point certificate. Numerical root data only proposes the rational bracket; acceptance uses exact arithmetic and outward interval guards.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"intersection_established": result["intersection_established"],
                      "seconds": report["seconds"]}), flush=True)
    if result["intersection_established"] is not True:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
