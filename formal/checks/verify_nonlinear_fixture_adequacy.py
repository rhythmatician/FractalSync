#!/usr/bin/env python3
"""Truth-only representation checks for the nonlinear rhythm experiment.

This is an offline diagnostic, not an estimator or a benchmark selector. It
derives polynomial rates, Bernstein controls, and harmonic matrices separately
from the fitting implementation. The core is used only for its declared config,
data containers, and a forward design/bounds cross-check. No optimizer, candidate
search, fit, replay, or forecast-selection function is called.

Unregularized coefficients are fitted to noiseless TRAINING rows at known timing
parameters, then checked on future rows. Exact reconstruction establishes that a
representation is available; it does not establish that a noisy optimizer finds
it, that the ridge solution is unbiased, or that physical clocks are identified.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from mixed_rhythm_fixtures import JsonValue, MixedFixture
from nonlinear_rhythm_fixtures import make_fixture
from nonlinear_rhythm_models import (
    Config, Frame, Spec, bounds_for as core_bounds, design as core_design,
)

FloatArray = NDArray[np.float64]
Record = dict[str, JsonValue]
DOMAIN = (0.0, 48.0)
FOURIER_FIXTURES = ("common_quadratic_fourier", "common_cubic_fourier")
TOLERANCE = 5e-11
PHASE_TOLERANCE = 2e-12


@dataclass(frozen=True)
class Polynomial:
    """Independent power-basis interpretation of fixture law metadata."""

    rate: float
    offset: float
    slope: float
    curvature: float

    def phase(self, times: FloatArray) -> FloatArray:
        # Integral from zero of rate + slope*(t-24) + curvature*(t-24)^2/2.
        linear = self.rate - 24.0*self.slope + 288.0*self.curvature
        quadratic = 0.5*self.slope - 12.0*self.curvature
        return self.offset + times*(linear + times*(quadratic + times*self.curvature/6.0))

    def rate_at(self, time: float) -> float:
        x = time - 24.0
        return self.rate + self.slope*x + 0.5*self.curvature*x*x

    def derivative_at(self, time: float) -> float:
        return self.slope + self.curvature*(time-24.0)

    def extrema(self, start: float, end: float) -> tuple[float, float]:
        times = [start, end]
        if self.curvature:
            vertex = 24.0 - self.slope/self.curvature
            if start < vertex < end:
                times.append(vertex)
        rates = [self.rate_at(time) for time in times]
        return min(rates), max(rates)


def number(value: JsonValue) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError("Expected a numeric law field")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Expected a finite law field")
    return result


def source_laws(fixture: MixedFixture) -> tuple[Polynomial, Polynomial]:
    records = fixture.metadata["source_phase_laws"]
    if not isinstance(records, list) or len(records) != 2:
        raise ValueError("Expected two source laws")
    laws = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Expected a source-law mapping")
        laws.append(Polynomial(*(number(record[key]) for key in
                                 ("rate", "offset", "slope", "curvature"))))
    return laws[0], laws[1]


def common_law(laws: tuple[Polynomial, Polynomial]) -> Polynomial:
    first, second = laws
    left = np.asarray([first.rate, first.slope, first.curvature])/3.0
    right = np.asarray([second.rate, second.slope, second.curvature])/4.0
    if not np.allclose(left, right, atol=1e-15, rtol=1e-15):
        raise ValueError("Fixture does not have the declared 3:4 common law")
    return Polynomial(float(left[0]), 0.0, float(left[1]), float(left[2]))


def duration_hops(seconds: float, dt: float) -> int:
    """Independent nearest-hop conversion with the declared half-up tolerance."""
    return int(math.floor(seconds/dt + 0.5 + 1e-8))


def windows(times: FloatArray, config: Config) -> list[tuple[int, int, int, Frame]]:
    dt = float(times[1]-times[0])
    if not np.allclose(np.diff(times), dt, atol=1e-12, rtol=0.0):
        raise ValueError("Adequacy check requires the fixed fixture cadence")
    train = duration_hops(config.train_seconds, dt)
    horizon = duration_hops(config.horizon_seconds, dt)
    stride = duration_hops(config.stride_seconds, dt)
    if train < 2 or horizon < 1 or stride < horizon:
        raise ValueError("Invalid complete disjoint-window schedule")
    result = []
    for origin in range(train-1, len(times)-horizon, stride):
        start_index, end_index = origin-train+1, origin+horizon
        first, last = float(times[start_index]), float(times[end_index])
        if first < DOMAIN[0]-1e-12 or last > DOMAIN[1]+1e-12:
            raise ValueError("Scheduled support crosses the polynomial fixture domain")
        frame = Frame(first, last-first, (first+float(times[origin]))/2.0,
                      (float(times[origin])-first)/2.0)
        result.append((start_index, origin, end_index, frame))
    if not result:
        raise ValueError("No complete scheduled windows")
    return result


def controls_for(law: Polynomial, degree: int, frame: Frame) -> FloatArray:
    first = law.rate_at(frame.start)
    last = law.rate_at(frame.start+frame.span)
    if degree == 2:
        if law.curvature != 0.0:
            raise ValueError("A cubic truth law has no exact two-control representation")
        return np.asarray([first, last], dtype=np.float64)
    if degree == 3:
        middle = first + frame.span*law.derivative_at(frame.start)/2.0
        return np.asarray([first, middle, last], dtype=np.float64)
    raise ValueError("Expected quadratic or cubic phase")


def integrated_controls(times: FloatArray, controls: FloatArray, frame: Frame) -> FloatArray:
    """Power-basis integration, independent of the core's Bernstein matrix."""
    u = (times-frame.start)/frame.span
    if controls.size == 2:
        return frame.span*(controls[0]*u + (controls[1]-controls[0])*u*u/2.0)
    if controls.size == 3:
        linear = controls[1]-controls[0]
        quadratic = controls[0]-2.0*controls[1]+controls[2]
        return frame.span*(controls[0]*u + linear*u*u + quadratic*u*u*u/3.0)
    raise ValueError("Expected two or three controls")


def independent_matrix(times: FloatArray, spec: Spec, parameters: FloatArray,
                       frame: Frame) -> FloatArray:
    x = (times-frame.wave_center)/frame.wave_scale
    columns = [np.ones(times.size)]
    if spec.wave_degree:
        columns.append(x)
    for group, orders in enumerate(spec.orders):
        owner = group if spec.kind == "separate" else 0
        first = owner*spec.phase_degree
        phase = integrated_controls(times, parameters[first:first+spec.phase_degree], frame)
        block = []
        for order in orders:
            angle = 2.0*math.pi*order*phase
            block.extend([np.cos(angle), np.sin(angle)])
        columns.extend(block)
        if spec.wave_degree:
            columns.extend([x*column for column in block])
    return np.column_stack(columns)


def independent_bounds(spec: Spec, config: Config) -> FloatArray:
    result = []
    for owner in range(spec.phase_count):
        groups = (spec.orders[owner],) if spec.kind == "separate" else spec.orders
        highest = max(max(group) for group in groups)
        low, high = config.source_bounds if spec.kind == "separate" else config.base_bounds
        high = min(high, config.maximum_frequency/highest)
        if spec.kind == "shared":
            if spec.ratio is None:
                raise ValueError("Shared form needs an integer ratio")
            low = max(low, config.source_bounds[0]/min(spec.ratio))
            high = min(high, config.source_bounds[1]/max(spec.ratio))
        result.extend([(low, high)]*spec.phase_degree)
    return np.asarray(result, dtype=np.float64)


def assert_close(error: float, tolerance: float, description: str) -> None:
    if not math.isfinite(error) or error > tolerance:
        raise AssertionError(f"{description}: {error:.17g} exceeds {tolerance:.17g}")


def inspect_parameters(times: FloatArray, laws: Sequence[Polynomial], spec: Spec,
                       frame: Frame, config: Config) -> tuple[FloatArray, Record]:
    parameters = np.concatenate([controls_for(law, spec.phase_degree, frame) for law in laws])
    bounds = independent_bounds(spec, config)
    assert_close(float(np.max(np.abs(bounds-np.asarray(core_bounds(spec, config))))),
                 1e-14, "Core/independent control-bound mismatch")
    lower_margin = float(np.min(parameters-bounds[:, 0]))
    upper_margin = float(np.min(bounds[:, 1]-parameters))
    if lower_margin < -1e-12 or upper_margin < -1e-12:
        raise AssertionError("Known generating controls are outside the model's declared domain")
    phase_error = 0.0
    intervals = []
    for owner, law in enumerate(laws):
        controls = parameters[owner*spec.phase_degree:(owner+1)*spec.phase_degree]
        exact = law.phase(times)-law.phase(np.asarray([frame.start]))[0]
        represented = integrated_controls(times, controls, frame)
        phase_error = max(phase_error, float(np.max(np.abs(exact-represented))))
        intervals.append(law.extrema(frame.start, frame.start+frame.span))
    assert_close(phase_error, PHASE_TOLERANCE, "Known phase/Bernstein conversion mismatch")
    maximum = max(intervals[g if spec.kind == "separate" else 0][1]*max(orders)
                  for g, orders in enumerate(spec.orders))
    if maximum > config.maximum_frequency+1e-12:
        raise AssertionError("Known harmonic exceeds the continuous physical bandwidth")
    matrix = independent_matrix(times, spec, parameters, frame)
    actual, _ = core_design(times, spec, parameters, frame, derivatives=False)
    design_error = float(np.max(np.abs(matrix-actual)))
    assert_close(design_error, TOLERANCE, "Core/independent harmonic design mismatch")
    return parameters, {
        "controls": parameters.tolist(), "control_bounds": bounds.tolist(),
        "minimum_lower_control_margin": lower_margin,
        "minimum_upper_control_margin": upper_margin,
        "maximum_phase_conversion_error_turns": phase_error,
        "maximum_core_design_absolute_error": design_error,
        "continuous_rate_intervals_hz": [list(interval) for interval in intervals],
        "maximum_continuous_harmonic_frequency_hz": maximum,
    }


def reconstruction(matrix: FloatArray, target: FloatArray, train_count: int) -> Record:
    coefficients, _, rank, singular = np.linalg.lstsq(
        matrix[:train_count], target[:train_count], rcond=1e-12)
    error = matrix@coefficients-target
    train_error = float(np.max(np.abs(error[:train_count])))
    future_error = float(np.max(np.abs(error[train_count:])))
    assert_close(train_error, TOLERANCE, "Noiseless training reconstruction mismatch")
    assert_close(future_error, TOLERANCE, "Noiseless future reconstruction mismatch")
    return {
        "training_rows": train_count, "future_rows": len(target)-train_count,
        "columns": matrix.shape[1], "rank": int(rank),
        "maximum_training_absolute_error": train_error,
        "maximum_future_absolute_error": future_error,
        "nonzero_singular_condition": float(singular[0]/singular[int(rank)-1]),
        "coefficient_fit": "Unregularized least squares on noiseless training rows only",
    }


def shared_spec(degree: int, affine: bool, harmonics: int) -> Spec:
    return Spec("shared", degree, int(affine),
                tuple(tuple(order*h for h in range(1, harmonics+1)) for order in (3, 4)), (3, 4))


def separate_spec(degree: int, affine: bool, harmonics: int) -> Spec:
    orders = tuple(range(1, harmonics+1))
    return Spec("separate", degree, int(affine), (orders, orders))


def quadratic_projection(times: FloatArray, target: FloatArray, train_count: int,
                         law: Polynomial, frame: Frame, config: Config) -> Record:
    """A specified oracle phase projection, not an optimized waveform model."""
    u = (times-frame.start)/frame.span
    phase_columns = np.column_stack((np.ones(len(times)), u, u*u))
    phase_coefficients = np.linalg.lstsq(phase_columns[:train_count],
                                        law.phase(times[:train_count]), rcond=1e-12)[0]
    controls = np.asarray([phase_coefficients[1]/frame.span,
                           (phase_coefficients[1]+2*phase_coefficients[2])/frame.span])
    spec = shared_spec(2, False, config.harmonics)
    matrix = independent_matrix(times, spec, controls, frame)
    coefficients = np.linalg.lstsq(matrix[:train_count], target[:train_count], rcond=1e-12)[0]
    scale = np.std(target[:train_count], axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    normalized = ((matrix@coefficients-target)/scale)**2
    bounds = independent_bounds(spec, config)
    return {
        "scope": "Conditional quadratic least-squares projection of known training phase, then noiseless coefficient fit. Neither a best quadratic waveform fit nor a bound on its achievable loss.",
        "projected_rate_controls": controls.tolist(),
        "controls_within_model_bounds": bool(np.all(controls >= bounds[:, 0]-1e-12)
                                             and np.all(controls <= bounds[:, 1]+1e-12)),
        "training_nmse": float(np.mean(normalized[:train_count])),
        "future_nmse": float(np.mean(normalized[train_count:])),
    }


def verify_fourier_fixture(name: str, seed: int, config: Config) -> Record:
    fixture = make_fixture(name, seed=seed, seconds=DOMAIN[1])
    law = common_law(source_laws(fixture))
    degree = 2 if name == "common_quadratic_fourier" else 3
    spec = shared_spec(degree, False, config.harmonics)
    target = fixture.truth["noiseless_observations"]+fixture.truth["baseline"][None, :]
    global_frame = Frame(0.0, 48.0, 24.0, 24.0)
    _, domain_check = inspect_parameters(fixture.times, (law,), spec, global_frame, config)
    records = []
    for start, origin, end, frame in windows(fixture.times, config):
        times = fixture.times[start:end+1]
        parameters, diagnostics = inspect_parameters(times, (law,), spec, frame, config)
        matrix = independent_matrix(times, spec, parameters, frame)
        train_count = origin-start+1
        fit_check = reconstruction(matrix, target[start:end+1], train_count)
        record: Record = {"origin": origin, "time_seconds": float(fixture.times[origin]),
                          "frame": asdict(frame), "forecast_end_seconds": float(times[-1]),
                          "parameters": diagnostics, "reconstruction": fit_check}
        if degree == 3:
            record["conditional_quadratic_phase_projection"] = quadratic_projection(
                times, target[start:end+1], train_count, law, frame, config)
        else:
            # The cubic family must also contain this exact quadratic fixture.
            elevated = shared_spec(3, False, config.harmonics)
            elevated_parameters, _ = inspect_parameters(times, (law,), elevated, frame, config)
            elevated_matrix = independent_matrix(times, elevated, elevated_parameters, frame)
            record["cubic_embedding"] = reconstruction(elevated_matrix, target[start:end+1], train_count)
        records.append(record)
    return {"name": name, "seed": seed, "phase_degree": degree, "status": "passed",
            "target": "Constructed noiseless signal plus deterministic channel baseline; stochastic noise omitted",
            "global_domain_parameter_check": domain_check, "scheduled_windows": len(records),
            "fixture_generator_sha256": fixture.metadata["generator_sha256"], "records": records}


def affine_target(times: FloatArray, laws: tuple[Polynomial, Polynomial], seed: int,
                  channels: int, harmonics: int) -> FloatArray:
    """Independent global-phase signal with affine cosine AND sine coefficients."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 47111]))
    intercept = rng.normal(0.0, 0.12, (2, harmonics, 2, channels))
    slope = rng.normal(0.0, 0.025, (2, harmonics, 2, channels))
    coordinate = (times-24.0)/24.0
    result = 1.5+coordinate[:, None]*rng.normal(0.0, 0.03, (1, channels))
    for source, law in enumerate(laws):
        phase = law.phase(times)
        for harmonic in range(1, harmonics+1):
            angle = 2.0*math.pi*harmonic*phase
            for component, oscillation in enumerate((np.cos(angle), np.sin(angle))):
                envelope = intercept[source, harmonic-1, component][None, :] + \
                    coordinate[:, None]*slope[source, harmonic-1, component][None, :]
                result += envelope*oscillation[:, None]
    return result


def verify_affine_mechanics(name: str, seed: int, config: Config) -> Record:
    fixture = make_fixture(name, seed=seed, seconds=DOMAIN[1])
    sources = source_laws(fixture)
    target = affine_target(fixture.times, sources, seed, fixture.observations.shape[1], config.harmonics)
    forms: list[tuple[Spec, tuple[Polynomial, ...]]] = [(separate_spec(3, True, config.harmonics), sources)]
    if name == "common_cubic_fourier":
        forms.insert(0, (shared_spec(3, True, config.harmonics), (common_law(sources),)))
    records = []
    for start, origin, end, frame in windows(fixture.times, config):
        times = fixture.times[start:end+1]
        checks = []
        for spec, laws in forms:
            parameters, diagnostics = inspect_parameters(times, laws, spec, frame, config)
            matrix = independent_matrix(times, spec, parameters, frame)
            checks.append({"family": spec.family, "parameters": diagnostics,
                           "reconstruction": reconstruction(matrix, target[start:end+1], origin-start+1)})
        records.append({"origin": origin, "time_seconds": float(fixture.times[origin]),
                        "forecast_end_seconds": float(times[-1]), "frame": asdict(frame), "checks": checks})
    return {"name": f"mechanical_affine_{name}", "seed": seed, "status": "passed",
            "scope": "Mechanical representability only. Free affine sine/cosine coefficients may absorb phase drift; no clock-count inference.",
            "target": "Independent global-phase H4 signal with seeded affine cosine/sine coefficients and a channel trend",
            "scheduled_windows": len(records), "forms_per_window": len(forms), "records": records}


def source_hashes() -> dict[str, str]:
    directory = Path(__file__).resolve().parent
    names = ("verify_nonlinear_fixture_adequacy.py", "nonlinear_rhythm_models.py",
             "nonlinear_rhythm_fixtures.py", "mixed_rhythm_models.py", "mixed_rhythm_fixtures.py")
    return {name: hashlib.sha256((directory/name).read_bytes()).hexdigest() for name in names}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, action="append",
                        help="Repeat for additional seeds; default43 is development data. Do not inspect held-out seeds before protocol freeze.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seeds = args.seed if args.seed is not None else [43]
    if any(seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        parser.error("Seeds must be distinct nonnegative integers")
    if args.output.exists():
        parser.error("Refusing to replace an existing adequacy receipt")
    config = Config()
    if config.harmonics != 4:
        parser.error("The declared fixture mechanics controls use H4")
    before = source_hashes()
    output: Record = {
        "schema": "nonlinear-rhythm-fixture-adequacy/1", "status": "running", "seeds": seeds,
        "config": asdict(config), "source_sha256": before,
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "independence": "Polynomial conversion, matrix construction, and coefficient reconstruction are implemented here. The core is used only for config/data containers and forward design/bounds comparisons; no fitting or selection code is called.",
        "interpretation": "Truth-only function-space adequacy, not optimizer success, ridge recovery, forecast validation, source separation, or causal clock identification.",
        "source_domain_seconds": list(DOMAIN), "reconstruction_absolute_tolerance": TOLERANCE,
        "phase_conversion_tolerance_turns": PHASE_TOLERANCE,
        "experiments": [], "failures": [],
    }
    experiments: list[Record] = []
    failures: list[Record] = []
    for seed in seeds:
        for name in FOURIER_FIXTURES:
            try:
                experiments.append(verify_fourier_fixture(name, seed, config))
            except (AssertionError, ValueError, KeyError, np.linalg.LinAlgError) as error:
                failures.append({"name": name, "seed": seed, "error": str(error)})
        for name in ("common_cubic_fourier", "separate_cubic_phase"):
            try:
                experiments.append(verify_affine_mechanics(name, seed, config))
            except (AssertionError, ValueError, KeyError, np.linalg.LinAlgError) as error:
                failures.append({"name": f"mechanical_affine_{name}", "seed": seed, "error": str(error)})
    after = source_hashes()
    unchanged = before == after
    output.update({"experiments": experiments, "failures": failures,
                   "source_sha256_at_end": after, "sources_unchanged_during_check": unchanged,
                   "status": "passed" if not failures and unchanged else "failed"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({"status": output["status"], "output": str(args.output),
                      "experiments": len(experiments), "failures": failures,
                      "sources_unchanged": unchanged}))
    return 0 if output["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
