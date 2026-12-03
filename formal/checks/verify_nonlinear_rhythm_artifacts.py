#!/usr/bin/env python3
"""Audit saved nonlinear rhythm forecasts without importing inference modules.

Only archived times and observations are read. Phase reconstruction uses power
polynomials, and ridge fits/complexity use centered, whitened singular values.
Truth arrays and construction labels never enter these numerical checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


PRODUCERS = {
    "mixed_rhythm_fixtures.py", "mixed_rhythm_models.py", "nonlinear_rhythm_fixtures.py",
    "nonlinear_rhythm_models.py", "run_nonlinear_rhythm_research.py",
}
FAMILIES = tuple(f"{kind}_{degree}_{wave}" for kind in ("shared", "separate")
                 for degree in (2, 3) for wave in (0, 1)) + ("periodic_3_0",)
BASELINES = ("mean", "ar", "trend")
ALL_NAMES = (*BASELINES, *FAMILIES)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_json(value: dict) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


class Checks:
    def __init__(self) -> None:
        self.maximum_errors: dict[str, float] = {}

    def close(self, label: str, actual, expected, *, rtol: float = 2e-9,
              atol: float = 2e-10) -> None:
        a, b = np.asarray(actual), np.asarray(expected)
        require(a.shape == b.shape, f"Shape mismatch for {label}: {a.shape} != {b.shape}")
        require(np.isfinite(a).all() and np.isfinite(b).all(), f"Nonfinite {label}")
        error = float(np.max(np.abs(a - b))) if a.size else 0.
        self.maximum_errors[label] = max(self.maximum_errors.get(label, 0.), error)
        require(np.allclose(a, b, rtol=rtol, atol=atol), f"{label} differs; maximum absolute error {error:.6g}")


def array_record(array: np.ndarray) -> dict:
    return {"shape": list(array.shape), "dtype": str(array.dtype),
            "sha256": hashlib.sha256(array.tobytes(order="C")).hexdigest()}


def normalization(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # A direct population SD is independent of the producer's max-amplitude
    # normalization. Explicitly handle exactly constant channels without a floor.
    mean = np.mean(values, axis=0)
    scale = np.std(values, axis=0)
    constant = np.all(values == values[0], axis=0)
    mean[constant] = values[0, constant]
    scale[constant] = 1.
    require(np.isfinite(scale).all() and np.all(scale > 0), "Invalid reference training scale")
    return (values - mean) / scale, mean, scale


def polynomial(controls: np.ndarray, degree: int, span: float) -> tuple[float, float, float]:
    """Power coefficients of instantaneous rate in elapsed physical seconds."""
    if degree == 2:
        return float(controls[0]), float((controls[1] - controls[0]) / span), 0.
    require(degree == 3, "Unsupported phase degree")
    return (float(controls[0]), float(2 * (controls[1] - controls[0]) / span),
            float((controls[0] - 2 * controls[1] + controls[2]) / span ** 2))


def phase_values(times: np.ndarray, controls: np.ndarray, degree: int, frame: dict) -> np.ndarray:
    elapsed = times - frame["start"]
    a, b, c = polynomial(controls, degree, frame["span"])
    return a * elapsed + b * elapsed ** 2 / 2 + c * elapsed ** 3 / 3


def rate_interval(controls: np.ndarray, degree: int, frame: dict,
                  first: float, last: float) -> tuple[float, float]:
    a, b, c = polynomial(controls, degree, frame["span"])
    endpoints = [first - frame["start"], last - frame["start"]]
    if c != 0 and endpoints[0] < -b / (2 * c) < endpoints[1]:
        endpoints.append(-b / (2 * c))
    rates = [a + b * t + c * t * t for t in endpoints]
    return min(rates), max(rates)


def matrix_at(times: np.ndarray, spec: dict, parameters: np.ndarray, frame: dict) -> np.ndarray:
    x = (times - frame["wave_center"]) / frame["wave_scale"]
    columns = [np.ones(len(times))]
    if spec["wave_degree"]:
        columns.append(x)
    degree = spec["phase_degree"]
    for group, orders in enumerate(spec["orders"]):
        owner = group if spec["kind"] == "separate" else 0
        phase = phase_values(times, parameters[owner * degree:(owner + 1) * degree], degree, frame)
        block = []
        for harmonic in orders:
            angle = 2 * np.pi * harmonic * phase
            block.extend((np.cos(angle), np.sin(angle)))
        columns.extend(block)
        if spec["wave_degree"]:
            columns.extend(x * column for column in block)
    return np.column_stack(columns)


def weights_for(spec: dict, config: dict) -> np.ndarray:
    result = [0.]
    if spec["wave_degree"]:
        result.append(config["slope_ridge_multiplier"])
    for orders in spec["orders"]:
        result.extend([1.] * (2 * len(orders)))
        if spec["wave_degree"]:
            result.extend([config["slope_ridge_multiplier"]] * (2 * len(orders)))
    return np.asarray(result)


def validate_representation(spec: dict, parameters: np.ndarray, config: dict) -> None:
    kind, degree, wave = spec["kind"], spec["phase_degree"], spec["wave_degree"]
    require(kind in ("shared", "separate", "periodic") and degree in (2, 3) and wave in (0, 1),
            "Unknown model representation")
    if kind == "periodic":
        require(degree == 3 and wave == 0 and len(spec["orders"]) == 1, "Unexpected periodic family")
        h = len(spec["orders"][0])
        require(h in config["template_harmonics"], "Undeclared dense harmonic count")
        expected_orders = [list(range(1, h + 1))]
    else:
        h = list(range(1, config["harmonics"] + 1))
        if kind == "shared":
            p, q = spec["ratio"]
            require(1 <= p < q <= 13 and math.gcd(p, q) == 1, "Undeclared shared ratio")
            expected_orders = [[p * k for k in h], [q * k for k in h]]
        else:
            expected_orders = [h, h]
    require(spec["orders"] == expected_orders, "Fourier support differs from declared representation")
    count = 2 if kind == "separate" else 1
    require(parameters.shape == (count * degree,) and np.isfinite(parameters).all(), "Invalid phase control shape/value")
    for owner in range(count):
        groups = [spec["orders"][owner]] if kind == "separate" else spec["orders"]
        maximum_order = max(max(group) for group in groups)
        lower, upper = config["source_bounds"] if kind == "separate" else config["base_bounds"]
        upper = min(upper, config["maximum_frequency"] / maximum_order)
        if kind == "shared":
            lower = max(lower, config["source_bounds"][0] / min(spec["ratio"]))
            upper = min(upper, config["source_bounds"][1] / max(spec["ratio"]))
        controls = parameters[owner * degree:(owner + 1) * degree]
        require(np.all(controls >= lower - 1e-9) and np.all(controls <= upper + 1e-9),
                "Phase controls violate the frozen conservative bounds")


def ridge_svd(matrix: np.ndarray, values: np.ndarray, penalty: np.ndarray
              ) -> tuple[np.ndarray, float, float]:
    """Eliminate the free intercept, whiten the penalty, then use singular values."""
    require(penalty[0] == 0 and np.all(penalty[1:] > 0), "Expected a free intercept and positive ridge weights")
    average_x, average_y = matrix[:, 1:].mean(axis=0), values.mean(axis=0)
    roots = np.sqrt(penalty[1:])
    standardized = (matrix[:, 1:] - average_x) / roots
    left, singular, right = np.linalg.svd(standardized, full_matrices=False)
    projected = left.T @ (values - average_y)
    beta_rest = (right.T @ ((singular / (1 + singular ** 2))[:, None] * projected)) / roots[:, None]
    coefficients = np.vstack((average_y - average_x @ beta_rest, beta_rest))
    residual = values - matrix @ coefficients
    objective = float((np.sum(residual ** 2) + np.sum(penalty[:, None] * coefficients ** 2)) / values.size)
    df = float(1 + np.sum(singular ** 2 / (1 + singular ** 2)))
    return coefficients, objective, df


def gamma_bits(value: int) -> int:
    require(isinstance(value, int) and value > 0, "Invalid gamma-coded integer")
    return 1 + 2 * int(math.floor(math.log2(value)))


def complexity(spec: dict, sample_count: int, channels: int, df: float) -> dict:
    count = len(spec["orders"]) if spec["kind"] == "separate" else 1
    nonlinear = count * spec["phase_degree"]
    bits = 5 + gamma_bits(len(spec["orders"][0]))
    if spec["kind"] == "shared":
        p, q = spec["ratio"]
        divisor = math.gcd(p, q)
        p, q = sorted((p // divisor, q // divisor))
        bits += gamma_bits(p) + gamma_bits(q)
    return {"linear_effective_df_per_channel": df, "nonlinear_parameter_count": nonlinear,
            "structural_bits": bits, "inner_sample_count": sample_count, "channel_count": channels,
            "normalized_complexity": (2 * channels * df + nonlinear * math.log(sample_count)
                                      + 2 * math.log(2) * bits) / (sample_count * channels)}


def check_complexity(checks: Checks, actual: dict, recorded: dict, stage: str) -> None:
    for field, value in actual.items():
        checks.close(f"{stage}_{field}", value, recorded[field])


def forecast_loss(actual: np.ndarray, prediction: np.ndarray, scale: np.ndarray) -> float:
    return float(np.mean(((actual - prediction) / scale) ** 2))


def baselines(times: np.ndarray, values: np.ndarray, future: np.ndarray, config: dict
              ) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    z, mean, scale = normalization(values)
    n, channels = values.shape
    center, width = (times[0] + times[-1]) / 2, (times[-1] - times[0]) / 2
    x = np.column_stack((np.ones(n), (times - center) / width))
    trend_beta, _, trend_df = ridge_svd(x, z, np.array([0., n * config["ridge_per_sample"] * config["slope_ridge_multiplier"]]))
    future_x = np.column_stack((np.ones(len(future)), (future - center) / width))
    predictions = {"mean": np.broadcast_to(mean, (len(future), channels)),
                   "trend": mean + (future_x @ trend_beta) * scale}
    order = config["ar_order"]
    indices = np.arange(order, n)[:, None] - np.arange(1, order + 1)[None, :]
    ar_prediction, ar_df = np.empty((len(future), channels)), 0.
    for channel in range(channels):
        x = np.column_stack((np.ones(n - order), z[indices, channel]))
        penalty = np.r_[0., np.full(order, .01 * (n - order))]
        coefficients, _, df = ridge_svd(x, z[order:, channel, None], penalty)
        coefficients = coefficients[:, 0]
        ar_df += df
        state = z[:, channel].tolist()
        for step in range(len(future)):
            value = coefficients[0] + sum(coefficients[j + 1] * state[-j - 1] for j in range(order))
            value = min(8., max(-8., float(value)))
            ar_prediction[step, channel] = value
            state.append(value)
    predictions["ar"] = mean + ar_prediction * scale
    costs = {}
    for name, df, bits in (("mean", float(channels), 3), ("trend", channels * trend_df, 3),
                           ("ar", ar_df, 3 + gamma_bits(order))):
        costs[name] = {"total_linear_effective_df": df, "structural_bits": bits,
                       "normalization_samples": n, "channel_count": channels,
                       "normalized_complexity": (2 * df + 2 * math.log(2) * bits) / (n * channels)}
    return predictions, costs


def evidence_outcome(history: list[dict], current: dict, policy_key: str, config: dict) -> str:
    if len(history) < config["minimum_history_blocks"]:
        return "warming"
    baseline = min(float(np.mean([row["baseline_losses"][name] for row in history])) for name in BASELINES)
    if baseline <= config["numerical_loss_floor"]:
        return "unresolved"
    averages = {name: float(np.mean([row["policies"][policy_key]["losses"][name] for row in history]))
                for name in FAMILIES}
    shared = min((name for name in FAMILIES if not name.startswith("separate")), key=averages.__getitem__)
    separate = min((name for name in FAMILIES if name.startswith("separate")), key=averages.__getitem__)
    required = math.ceil(config["consistent_fraction"] * len(history) - 1e-12)
    sufficient = {}
    mapping = current["policies"][policy_key]["family_fits"]
    for name in (shared, separate):
        count = sum(row["policies"][policy_key]["losses"][name] <=
                    (1 - config["baseline_gain"]) * min(row["baseline_losses"].values()) for row in history)
        coverage = min(current["fits"][mapping[name]]["observed_base_cycles"])
        sufficient[name] = (averages[name] <= (1 - config["baseline_gain"]) * baseline and count >= required
                            and coverage >= config["minimum_base_cycles"])
    gains = [min(row["fits"][row["policies"][policy_key]["family_fits"][separate]]["future_ablation_losses"])
             - row["policies"][policy_key]["losses"][separate] for row in history]
    supported = sum(gain >= max(config["numerical_loss_floor"], config["ablation_gain"] * min(row["baseline_losses"].values()))
                    for gain, row in zip(gains, history, strict=True))
    additional = (sufficient[separate] and supported >= required
                  and float(np.mean(gains)) >= max(config["numerical_loss_floor"], config["ablation_gain"] * baseline)
                  and min(current["fits"][mapping[separate]]["conditional_rank_per_family"]) > 0
                  and averages[separate] <= (1 - config["additional_phase_gain"]) * averages[shared])
    return "additional_phase_forecast_gain" if additional else (
        "one_phase_forecast_gain" if sufficient[shared] else "unresolved")


def audit_experiment(path: Path, protocol: dict | None, protocol_digest: str | None,
                     source_directory: Path | None) -> dict:
    output = json.loads(path.read_text())
    require(output["schema"] == "nonlinear-rhythm-experiment/1", "Unsupported experiment schema")
    require(output["status"] == "completed", f"Cannot audit incomplete experiment {path.name}: {output['status']}")
    config = output["config"]
    require(output["config_sha256"] == hashlib.sha256(canonical_json(config).encode()).hexdigest(), "Config hash mismatch")
    require(set(output["source_sha256"]) == PRODUCERS, "Incomplete producer provenance")
    require(output["truth_provided_to_replay"] is False, "Truth was marked as an inference input")
    if protocol is not None:
        require(protocol["config"] == config, "Configuration differs from frozen protocol")
        require(output["protocol"] is not None and output["protocol"]["sha256"] == protocol_digest,
                "Experiment frozen protocol receipt mismatch")
        if output["metadata"].get("kind") in ("native_full_recording", "native_recording_context"):
            require(output["metadata"]["evidence_sha256"] == protocol["native_evidence_sha256"],
                    "Native source evidence differs from frozen protocol")
    source_root = source_directory if source_directory is not None else path.parent / "source-snapshot"
    for name, digest in output["source_sha256"].items():
        if protocol is not None:
            require(protocol["source_sha256"][name] == digest, f"Frozen producer mismatch: {name}")
        require(sha256(source_root / name) == digest, f"Producer source mismatch: {name}")
    input_receipt = output["input_archive"]
    require(input_receipt["inference_array_names"] == ["times", "observations"], "Unexpected inference arrays")
    require(input_receipt["truth_provided_to_replay"] is False, "Unexpected archived truth authority")
    input_path = path.parent / input_receipt["file"]
    require(sha256(input_path) == input_receipt["sha256"], "Input archive hash mismatch")
    with np.load(input_path, allow_pickle=False) as data:
        require(str(data["schema"]) == "nonlinear-rhythm-input/1", "Unsupported archived input schema")
        times, values = data["times"].copy(), data["observations"].copy()
    for name, array in (("times", times), ("observations", values)):
        require(array_record(array) == output[name] == input_receipt["arrays"][name], f"Input array mismatch: {name}")
    require(output["input_arrays_unchanged_after_replay"], "Replay input mutation reported")
    dt = float((times[16] - times[0]) / 16)
    require(dt > 0 and np.allclose(np.diff(times), dt, atol=1e-9, rtol=1e-6), "Irregular input cadence")
    hops = lambda duration: int(math.floor(duration / dt + .5 + 1e-8))
    train, horizon, stride, validation = [hops(config[key]) for key in
                                        ("train_seconds", "horizon_seconds", "stride_seconds", "validation_seconds")]
    split = train - validation
    replay = output["replay"]
    records = replay["records"]
    expected_policies = {format(weight, ".17g") for weight in config["complexity_weights"]}
    require(replay["config"] == config, "Replay configuration mismatch")
    expected_origins = output["requested_origins"]
    if expected_origins is None:
        expected_origins = list(range(train - 1, len(times) - horizon, stride))
    require([row["origin"] for row in records] == expected_origins, "Forecast origins differ from requested scope")
    require(all(b - a >= horizon for a, b in zip(expected_origins, expected_origins[1:])), "Unmatured forecast history")
    require(output["summary"] == replay["summary"], "Runner changed replay summary")
    checks = Checks()
    fits_count = alias_count = ablation_count = 0
    maximum_frequency = 0.
    for number, record in enumerate(records):
        require(set(record["policies"]) == expected_policies, "Incomplete complexity sensitivity policies")
        require(set(record["baseline_forecasts"]) == set(BASELINES), "Incomplete baseline forecasts")
        require(set(record["fit_losses"]) == set(record["fits"]) == set(record["forecast_first"])
                == set(record["forecast_last"]), "Incomplete saved waveform forecasts")
        origin = record["origin"]
        require(origin >= train - 1 and origin + horizon < len(times), "Incomplete forecast support")
        train_t, train_y = times[origin - train + 1:origin + 1], values[origin - train + 1:origin + 1]
        future_t, actual = times[origin + 1:origin + horizon + 1], values[origin + 1:origin + horizon + 1]
        inner_t, inner_y = train_t[:split], train_y[:split]
        z, mean, scale = normalization(train_y)
        inner_z, inner_mean, inner_scale = normalization(inner_y)
        frame = {"start": float(train_t[0]), "span": float(future_t[-1] - train_t[0]),
                 "wave_center": float((train_t[0] + train_t[-1]) / 2),
                 "wave_scale": float((train_t[-1] - train_t[0]) / 2)}
        checks.close("origin_time", record["time_seconds"], train_t[-1], rtol=0., atol=1e-12)
        checks.close("forecast_endpoint", record["forecast_end_seconds"], future_t[-1], rtol=0., atol=1e-12)
        aliases_by_family: dict[str, list[dict]] = {}
        for fit in record["fits"].values():
            if fit["family"] in aliases_by_family:
                require(aliases_by_family[fit["family"]] == fit["competing_validation_aliases"], "Inconsistent duplicate alias lists")
            else:
                aliases_by_family[fit["family"]] = fit["competing_validation_aliases"]
        require(set(aliases_by_family) == set(FAMILIES), "Incomplete model families")
        for aliases in aliases_by_family.values():
            require([alias["candidate_index"] for alias in aliases] == list(range(len(aliases))),
                    "Invalid inner alias indices")
            for alias in aliases:
                spec, parameters = alias["spec"], np.asarray(alias["parameters"])
                validate_representation(spec, parameters, config)
                matrix = matrix_at(inner_t, spec, parameters, frame)
                penalty = config["ridge_per_sample"] * len(inner_t) * weights_for(spec, config)
                beta, _, df = ridge_svd(matrix, inner_z, penalty)
                prediction = inner_mean + (matrix_at(train_t[split:], spec, parameters, frame) @ beta) * inner_scale
                checks.close("inner_validation_loss", forecast_loss(train_y[split:], prediction, inner_scale), alias["validation_loss"])
                check_complexity(checks, complexity(spec, len(inner_t), values.shape[1], df), alias["complexity"], "inner")
                alias_count += 1
        baseline_predictions, baseline_costs = baselines(train_t, train_y, future_t, config)
        for name in BASELINES:
            stored = np.asarray(record["baseline_forecasts"][name])
            checks.close("baseline_standardized_prediction", (baseline_predictions[name] - stored) / scale,
                         np.zeros_like(stored), atol=2e-8)
            checks.close("baseline_loss", forecast_loss(actual, baseline_predictions[name], scale), record["baseline_losses"][name])
            check_complexity(checks, baseline_costs[name], record["baseline_complexities"][name], "baseline")
        for fit_key, fit in record["fits"].items():
            fits_count += 1
            spec, parameters = fit["spec"], np.asarray(fit["parameters"])
            validate_representation(spec, parameters, config)
            require(fit["family"] == f"{spec['kind']}_{spec['phase_degree']}_{spec['wave_degree']}",
                    "Spec/family disagreement")
            for key, value in frame.items():
                checks.close("frame", fit["frame"][key], value, rtol=0., atol=2e-12)
            checks.close("training_mean_standardized", (np.asarray(fit["training_mean"]) - mean) / scale,
                         np.zeros_like(mean), atol=2e-12)
            checks.close("training_scale_relative", np.asarray(fit["training_scale"]) / scale, np.ones_like(scale), atol=2e-12)
            matrix, future = matrix_at(train_t, spec, parameters, frame), matrix_at(future_t, spec, parameters, frame)
            penalty = config["ridge_per_sample"] * len(train_t) * weights_for(spec, config)
            beta, objective, df = ridge_svd(matrix, z, penalty)
            coefficients = np.asarray(fit["coefficients"])
            checks.close("profile_coefficients", beta, coefficients, rtol=2e-8, atol=2e-9)
            checks.close("profile_objective", objective, fit["training_objective"])
            check_complexity(checks, complexity(spec, len(train_t), values.shape[1], df), fit["full_complexity"], "full")
            selected_index = int(fit_key.split(":candidate")[1])
            selected_alias = next(a for a in aliases_by_family[fit["family"]] if a["candidate_index"] == selected_index)
            require(fit["complexity"] == selected_alias["complexity"], "Selected inner complexity mismatch")
            require(fit["validation_loss"] == selected_alias["validation_loss"], "Selected validation loss mismatch")
            prediction = mean + (future @ coefficients) * scale
            checks.close("waveform_endpoint_standardized", (prediction[0] - record["forecast_first"][fit_key]) / scale,
                         np.zeros_like(mean), atol=2e-8)
            checks.close("waveform_endpoint_standardized", (prediction[-1] - record["forecast_last"][fit_key]) / scale,
                         np.zeros_like(mean), atol=2e-8)
            checks.close("waveform_loss", forecast_loss(actual, prediction, scale), record["fit_losses"][fit_key])
            singular = np.linalg.svd(matrix, compute_uv=False)
            threshold = singular[0] * 1e-10
            full_rank = int(np.sum(singular > threshold))
            require(full_rank == fit["rank"] and matrix.shape[1] == fit["columns"], "Recorded design rank/dimension mismatch")
            degree = spec["phase_degree"]
            phase_count = len(spec["orders"]) if spec["kind"] == "separate" else 1
            intervals, cycles = [], []
            for owner in range(phase_count):
                controls = parameters[owner * degree:(owner + 1) * degree]
                intervals.append(rate_interval(controls, degree, frame, train_t[0], future_t[-1]))
                phases = phase_values(train_t[[0, -1]], controls, degree, frame)
                cycles.append(float(phases[1] - phases[0]))
            require(min(pair[0] for pair in intervals) > 0, "Nonpositive continuous modeled rate")
            frequency = max(intervals[g if spec["kind"] == "separate" else 0][1] * max(orders)
                            for g, orders in enumerate(spec["orders"]))
            require(frequency <= config["maximum_frequency"] + 1e-9, "Temporal bandwidth violation")
            maximum_frequency = max(maximum_frequency, frequency)
            checks.close("continuous_rate_intervals", intervals, fit["continuous_rate_intervals"], atol=2e-11)
            checks.close("observed_base_cycles", cycles, fit["observed_base_cycles"], atol=2e-11)
            checks.close("maximum_frequency", frequency, fit["maximum_modeled_frequency"], atol=2e-11)
            if spec["kind"] == "separate":
                offset, conditional, losses = 1 + spec["wave_degree"], [], []
                for orders in spec["orders"]:
                    width = 2 * len(orders) * (1 + spec["wave_degree"])
                    keep = list(range(offset)) + list(range(offset + width, matrix.shape[1]))
                    reduced = matrix[:, keep]
                    reduced_beta, _, _ = ridge_svd(reduced, z, penalty[keep])
                    reduced_prediction = mean + (future[:, keep] @ reduced_beta) * scale
                    losses.append(forecast_loss(actual, reduced_prediction, scale))
                    conditional.append(full_rank - int(np.sum(np.linalg.svd(reduced, compute_uv=False) > threshold)))
                    offset += width
                    ablation_count += 1
                checks.close("ablation_loss", losses, fit["future_ablation_losses"])
                require(conditional == fit["conditional_rank_per_family"], "Conditional family rank mismatch")
        history = records[max(0, number - config["history_blocks"]):number]
        require(record["selection_used_matured_blocks"] == len(history), "Incorrect matured history count")
        mature = len(history) >= config["minimum_history_blocks"]
        for options, selected_key, loss_key in ((BASELINES, "baseline_selected", "baseline_selected_loss"),
                                                (("mean", "ar"), "legacy_mean_ar_selected", "legacy_mean_ar_selected_loss")):
            chosen = min(options, key=lambda name: np.mean([row["baseline_losses"][name] for row in history])) if mature else "mean"
            require(record[selected_key] == chosen, "Restricted causal baseline choice mismatch")
            checks.close("restricted_selected_loss", record[loss_key], record["baseline_losses"][chosen])
        for key, policy in record["policies"].items():
            weight = policy["complexity_weight"]
            require(format(weight, ".17g") == key and weight in config["complexity_weights"], "Invalid complexity policy key")
            require(set(policy["family_fits"]) == set(policy["losses"]) == set(FAMILIES), "Incomplete policy family menu")
            for family, fit_key in policy["family_fits"].items():
                aliases = aliases_by_family[family]
                winner = min(aliases, key=lambda alias: (alias["validation_loss"] + weight * alias["complexity"]["normalized_complexity"], alias["candidate_index"]))
                require(fit_key == f"{family}:candidate{winner['candidate_index']}", "Inner complexity preference mismatch")
                checks.close("policy_family_loss", policy["losses"][family], record["fit_losses"][fit_key])
            scores = {}
            for name in ALL_NAMES:
                terms = []
                for row in history:
                    if name in BASELINES:
                        loss = row["baseline_losses"][name]
                        cost = row["baseline_complexities"][name]["normalized_complexity"]
                    else:
                        previous_policy = row["policies"][key]
                        loss = previous_policy["losses"][name]
                        cost = row["fits"][previous_policy["family_fits"][name]]["full_complexity"]["normalized_complexity"]
                    terms.append(loss + weight * cost)
                scores[name] = float(np.mean(terms)) if terms else None
                if terms:
                    checks.close("historical_penalized_score", scores[name], policy["historical_penalized_scores"][name])
                else:
                    require(policy["historical_penalized_scores"][name] is None, "Nonempty score before history exists")
            chosen = min(ALL_NAMES, key=scores.__getitem__) if mature else "mean"
            restricted = min(BASELINES, key=scores.__getitem__) if mature else "mean"
            require(policy["selected"] == chosen and policy["baseline_selected"] == restricted, "Causal penalized selection mismatch")
            selected_loss = record["baseline_losses"][chosen] if chosen in BASELINES else policy["losses"][chosen]
            checks.close("policy_selected_loss", selected_loss, policy["selected_loss"])
            checks.close("policy_baseline_selected_loss", record["baseline_losses"][restricted], policy["baseline_selected_loss"])
            require(policy["predictive_evidence"]["outcome"] == evidence_outcome(history, record, key, config), "Predictive evidence state mismatch")
    summary = replay["summary"]
    require(set(summary["policies"]) == expected_policies, "Incomplete policy summaries")
    mature_records = [row for row in records if row["selection_used_matured_blocks"] >= config["minimum_history_blocks"]]
    require(summary["origins"] == len(records) and summary["mature_origins"] == len(mature_records), "Summary origin count mismatch")

    def aggregate(field: str, observed: list[float], recorded) -> None:
        if observed:
            checks.close(field, float(np.mean(observed)), recorded)
        else:
            require(recorded is None, f"Nonempty summary before maturity: {field}")

    aggregate("summary_baseline_selector", [row["baseline_selected_loss"] for row in mature_records], summary["mature_baseline_selector_nmse"])
    aggregate("summary_legacy_selector", [row["legacy_mean_ar_selected_loss"] for row in mature_records], summary["mature_legacy_mean_ar_selector_nmse"])
    for name in BASELINES:
        aggregate("summary_fixed_baseline", [row["baseline_losses"][name] for row in mature_records], summary["mature_fixed_baseline_nmse"][name])
    for key, policy_summary in summary["policies"].items():
        rows = [row["policies"][key] for row in mature_records]
        aggregate("summary_policy_selected", [row["selected_loss"] for row in rows], policy_summary["mature_selected_nmse"])
        aggregate("summary_policy_baseline", [row["baseline_selected_loss"] for row in rows], policy_summary["mature_penalized_baseline_selector_nmse"])
        for name in FAMILIES:
            aggregate("summary_policy_family", [row["losses"][name] for row in rows], policy_summary["mature_model_nmse"][name])
        require(policy_summary["mature_selections"] == {name: sum(row["selected"] == name for row in rows) for name in ALL_NAMES}, "Summary selection counts mismatch")
        require(policy_summary["mature_evidence_states"] == {state: sum(row["predictive_evidence"]["outcome"] == state for row in rows)
                                                              for state in ("unresolved", "one_phase_forecast_gain", "additional_phase_forecast_gain")}, "Summary evidence counts mismatch")
    return {"name": output["name"], "experiment_file": path.name, "experiment_sha256": sha256(path),
            "input_archive_sha256": input_receipt["sha256"], "status": "passed",
            "protocol_verified": protocol is not None, "source_sha256": output["source_sha256"],
            "origins": len(records), "mature_origins": len(mature_records),
            "waveform_blocks_reconstructed": fits_count, "inner_aliases_refitted": alias_count,
            "baseline_blocks_reconstructed": len(BASELINES) * len(records),
            "ablation_blocks_reconstructed": ablation_count,
            "maximum_modeled_frequency_hz": maximum_frequency,
            "maximum_absolute_discrepancies": checks.maximum_errors, "verified_summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-directory", type=Path, action="append")
    source.add_argument("--experiment", type=Path, action="append")
    parser.add_argument("--protocol", type=Path, help="Optional frozen protocol; omit only for development audits")
    parser.add_argument("--source-directory", type=Path,
                        help="Exact producer/dependency files in a pinned repository, replacing bundled snapshots")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text()) if args.protocol is not None else None
    if protocol is not None:
        require(protocol["schema"] == "nonlinear-rhythm-frozen-protocol/1", "Unsupported frozen protocol")
    protocol_digest = sha256(args.protocol) if args.protocol is not None else None
    experiments = args.experiment or []
    indexes = []
    if args.run_directory:
        for directory in args.run_directory:
            index_path = directory / "index.json"
            index = json.loads(index_path.read_text())
            indexes.append({"file": str(index_path), "sha256": sha256(index_path), "status_at_audit": index["status"]})
            for entry in index["experiments"]:
                path = directory / entry["file"]
                require(sha256(path) == entry["sha256"], "Experiment hash differs from runner index")
                experiments.append(path)
    require(bool(experiments), "No completed experiment files supplied")
    results = []
    for path in experiments:
        result = audit_experiment(path, protocol, protocol_digest, args.source_directory)
        results.append(result)
        print(json.dumps({"experiment": path.name, "status": "passed", "origins": result["origins"],
                          "waveform_blocks": result["waveform_blocks_reconstructed"]}), flush=True)
    receipt = {"schema": "nonlinear-rhythm-independent-audit/1", "status": "passed",
               "auditor_sha256": sha256(Path(__file__)), "protocol_sha256": protocol_digest,
               "protocol_verified": protocol is not None,
               "source_verification_mode": "explicit_source_directory" if args.source_directory is not None else "bundled_snapshots",
               "method": "No inference imports or truth arrays; power-basis phases, centered/whitened SVD ridge fits, full forecast/loss reconstruction, both complexity stages and causal policy/evidence/summary checks",
               "run_indexes": indexes, "experiments": results,
               "total_origins": sum(row["origins"] for row in results),
               "total_waveform_blocks": sum(row["waveform_blocks_reconstructed"] for row in results),
               "total_baseline_blocks": sum(row["baseline_blocks_reconstructed"] for row in results),
               "total_inner_aliases": sum(row["inner_aliases_refitted"] for row in results),
               "total_ablation_blocks": sum(row["ablation_blocks_reconstructed"] for row in results)}
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "status": "passed", "experiments": len(results)}), flush=True)


if __name__ == "__main__":
    main()
