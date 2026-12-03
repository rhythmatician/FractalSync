"""Independent finite-horizon phase diagnostic; never imported by runtime/training.

This evaluates supplied synthetic complex coefficients, NOT PCM extraction,
CycleBank execution, synchronization causation, or perceptual correspondence.
The prospective relation 3*phi_1 - 4*phi_2, fit window, forecast horizon, and
controls are fixed before evaluation. See docs/research/163-covariant-phase-
harmonics.md for the existing phase-harmonic and epoch-identifiability results.

Run from the repository root with its venv:
    .venv/bin/python formal/checks/check_finite_phase_relations.py --out DIR
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform
from typing import TypeAlias

import matplotlib
import numpy as np
from numpy.typing import NDArray


FloatArray: TypeAlias = NDArray[np.float64]
ComplexArray: TypeAlias = NDArray[np.complex128]
BoolArray: TypeAlias = NDArray[np.bool_]
JsonValue: TypeAlias = (
    None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]
)


@dataclass(frozen=True)
class Config:
    sample_rate_hz: int = 100
    duration_seconds: int = 48
    history_seconds: int = 4
    horizon_seconds: float = 0.5
    origin_stride_seconds: float = 0.25
    amplitude_floor: float = 0.2
    seed: int = 343140

    @property
    def history_samples(self) -> int:
        return self.history_seconds * self.sample_rate_hz

    @property
    def horizon_samples(self) -> int:
        return round(self.horizon_seconds * self.sample_rate_hz)

    @property
    def origin_stride_samples(self) -> int:
        return round(self.origin_stride_seconds * self.sample_rate_hz)

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "sample_rate_hz": self.sample_rate_hz,
            "duration_seconds": self.duration_seconds,
            "history_seconds": self.history_seconds,
            "history_samples": self.history_samples,
            "horizon_seconds": self.horizon_seconds,
            "origin_stride_seconds": self.origin_stride_seconds,
            "amplitude_floor": self.amplitude_floor,
            "seed": self.seed,
            "prospective_integer_relation": [3, -4],
            "fit": "ordinary least squares on unwrapped phase, contiguous valid past only",
            "origin_grid": "sample index congruent to history_samples - 1 modulo stride",
            "phase_increments": "unwrap requires resolved adjacent relation phases; not a general alias test",
        }


@dataclass(frozen=True)
class Fixture:
    name: str
    description: str
    times: FloatArray
    z1: ComplexArray
    z2: ComplexArray
    relation_phase: FloatArray


@dataclass(frozen=True)
class Fit:
    phase_at_origin: float
    observed_phase_at_origin: float
    signed_rate_hz: float
    raw_concentration: float
    detrended_concentration: float


@dataclass(frozen=True)
class Forecast:
    origin_index: int
    epoch: int
    fit: Fit
    predicted_relation: complex
    held_relation: complex


@dataclass(frozen=True)
class Evaluated:
    fixture: Fixture
    relation: ComplexArray
    valid: BoolArray
    epochs: NDArray[np.int64]
    forecasts: list[Forecast]
    scores: FloatArray
    rejected_origins: int
    unobserved_targets: int
    invalid_targets: int
    different_epoch_targets: int


def smooth_step(u: FloatArray) -> FloatArray:
    v = np.clip(u, 0.0, 1.0)
    return 6.0 * v**5 - 15.0 * v**4 + 10.0 * v**3


def make_fixtures(config: Config) -> list[Fixture]:
    """Truth generation is independent of the past-only forecast functions."""
    times = np.arange(config.duration_seconds * config.sample_rate_hz, dtype=float)
    times /= config.sample_rate_hz
    detuned = 0.3 + 2.0 * np.pi * 0.25 * times
    rng = np.random.default_rng(config.seed)
    diffusion = np.cumsum(
        rng.normal(0.0, np.sqrt(2.0 * 0.7 / config.sample_rate_hz), times.size)
    )
    slips = np.zeros_like(times)
    for start in (12.2, 25.7, 37.1):
        slips += 2.0 * np.pi * smooth_step((times - start) / 0.4)
    unit_amplitude = np.ones_like(times)
    interrupted = np.ones_like(times)
    interrupted[((times >= 10.0) & (times < 11.5))
                | ((times >= 20.0) & (times < 20.2))
                | ((times >= 30.0) & (times < 30.8))] = 0.0
    # Give each regained phase epoch an unrelated offset. An estimator must
    # not infer a bridge through the amplitude-zero intervals.
    gap_phase = (detuned + 1.1 * (times >= 11.5)
                 + 0.65 * (times >= 20.2) - 0.8 * (times >= 30.8))
    specifications: list[tuple[str, str, FloatArray, FloatArray]] = [
        ("locked", "constant relation phase 0.3 rad", np.full_like(times, 0.3), unit_amplitude),
        ("near_detuned", "constant relation detuning +0.25 Hz", detuned, unit_amplitude),
        ("slow_drift", "relation detuning 0.12 + 0.004*t Hz",
         0.3 + 2.0 * np.pi * (0.12 * times + 0.002 * times**2), unit_amplitude),
        ("unannounced_slips", "+0.25 Hz with three smooth 2*pi slips over 0.4 s",
         detuned + slips, unit_amplitude),
        ("phase_diffusion", "+0.25 Hz with Wiener phase diffusion D=0.7 rad^2/s",
         detuned + diffusion, unit_amplitude),
        ("amplitude_gaps", "+0.25 Hz; three zero-support gaps, independent regained phase offsets",
         gap_phase, interrupted),
    ]
    phase1 = 2.0 * np.pi * 4.0 * times
    return [
        Fixture(name, description, times, np.exp(1j * phase1),
                amplitude * np.exp(1j * (3.0 * phase1 - phase) / 4.0), phase)
        for name, description, phase, amplitude in specifications
    ]


def observe_relation(fixture: Fixture, config: Config) -> tuple[ComplexArray, BoolArray]:
    """No phase is supplied when either coefficient has insufficient support."""
    amp1, amp2 = np.abs(fixture.z1), np.abs(fixture.z2)
    valid = (amp1 >= config.amplitude_floor) & (amp2 >= config.amplitude_floor)
    relation = np.zeros(fixture.times.size, dtype=np.complex128)
    relation[valid] = ((fixture.z1[valid] / amp1[valid])**3
                       * np.conj((fixture.z2[valid] / amp2[valid])**4))
    return relation, valid


def fit_past(history: ComplexArray, config: Config) -> Fit:
    """Receives only a contiguous valid window ending at the forecast origin."""
    if history.size != config.history_samples:
        raise ValueError("A complete contiguous past window is required")
    relative_times = np.arange(1 - history.size, 1, dtype=float) / config.sample_rate_hz
    phase = np.unwrap(np.angle(history))
    centered_times = relative_times - relative_times.mean()
    angular_rate = float(np.dot(centered_times, phase - phase.mean())
                         / np.dot(centered_times, centered_times))
    intercept = float(phase.mean() - angular_rate * relative_times.mean())
    residual = history * np.exp(-1j * (intercept + angular_rate * relative_times))
    return Fit(intercept, float(np.angle(history[-1])), angular_rate / (2.0 * np.pi),
               float(abs(np.mean(history))), float(abs(np.mean(residual))))


def emit_forecasts(
    relation: ComplexArray, valid: BoolArray, config: Config
) -> tuple[list[Forecast], NDArray[np.int64], int]:
    """One forward pass. Future targets are neither read nor scored here.

    Reset history on amplitude withdrawal. Each regained phase is a new epoch.
    Forecasts are emitted even near EOF; the scorer records unobserved targets.
    """
    history: deque[complex] = deque(maxlen=config.history_samples)
    forecasts: list[Forecast] = []
    epochs = np.full(relation.size, -1, dtype=np.int64)
    epoch, previous_valid, rejected = -1, False, 0
    for index, (value, supported) in enumerate(zip(relation, valid, strict=True)):
        if supported:
            if not previous_valid:
                epoch += 1
            epochs[index] = epoch
            history.append(complex(value))
        else:
            history.clear()
        previous_valid = bool(supported)
        on_grid = ((index - config.history_samples + 1)
                   % config.origin_stride_samples == 0)
        if index < config.history_samples - 1 or not on_grid:
            continue
        if len(history) != config.history_samples:
            rejected += 1
            continue
        fit = fit_past(np.asarray(history, dtype=np.complex128), config)
        prediction = np.exp(1j * (fit.phase_at_origin
                                 + 2.0 * np.pi * fit.signed_rate_hz * config.horizon_seconds))
        forecasts.append(Forecast(index, epoch, fit, complex(prediction), complex(value)))
    return forecasts, epochs, rejected


def evaluate(fixture: Fixture, config: Config) -> Evaluated:
    relation, valid = observe_relation(fixture, config)
    forecasts, epochs, rejected = emit_forecasts(relation, valid, config)
    scores: list[list[float]] = []
    unobserved, invalid, different_epoch = 0, 0, 0
    for forecast in forecasts:
        target = forecast.origin_index + config.horizon_samples
        if target >= relation.size:
            unobserved += 1
            continue
        if not valid[target]:
            invalid += 1
            continue
        if int(epochs[target]) != forecast.epoch:
            different_epoch += 1
            continue
        observed = relation[target]
        error = float(np.angle(observed * np.conj(forecast.predicted_relation)))
        held_error = float(np.angle(observed * np.conj(forecast.held_relation)))
        fit = forecast.fit
        scores.append([float(fixture.times[forecast.origin_index]), float(forecast.epoch),
                       fit.raw_concentration, fit.detrended_concentration,
                       fit.signed_rate_hz, error, held_error])
    return Evaluated(fixture, relation, valid, epochs, forecasts,
                     np.asarray(scores, dtype=float), rejected, unobserved, invalid,
                     different_epoch)


def summarize(result: Evaluated) -> dict[str, JsonValue]:
    scores = result.scores
    if not len(scores):
        raise ValueError("Fixture produced no scored forecasts")
    errors, held_errors = scores[:, 5], scores[:, 6]
    return {
        "description": result.fixture.description,
        "valid_samples": int(result.valid.sum()),
        "epochs": int(result.epochs.max() + 1),
        "emitted_forecasts": len(result.forecasts),
        "rejected_origins_missing_contiguous_support": result.rejected_origins,
        "unobserved_future_targets": result.unobserved_targets,
        "invalid_future_targets": result.invalid_targets,
        "different_epoch_future_targets": result.different_epoch_targets,
        "scored_forecasts": len(scores),
        "median_raw_concentration": float(np.median(scores[:, 2])),
        "median_detrended_concentration": float(np.median(scores[:, 3])),
        "mean_signed_rate_hz": float(scores[:, 4].mean()),
        "predicted_phase_rmse_rad": float(np.sqrt(np.mean(errors**2))),
        "held_phase_rmse_rad": float(np.sqrt(np.mean(held_errors**2))),
        "predicted_mean_chordal_squared_error": float(np.mean(2.0 - 2.0 * np.cos(errors))),
        "held_mean_chordal_squared_error": float(np.mean(2.0 - 2.0 * np.cos(held_errors))),
        "predicted_fraction_within_0_25_rad": float(np.mean(np.abs(errors) <= 0.25)),
        "score_columns": ["origin_seconds", "epoch", "raw_concentration",
                          "detrended_concentration", "signed_rate_hz",
                          "predicted_error_rad", "held_error_rad"],
        "scores": [[float(value) for value in row] for row in scores],
    }


def check_scope_guards(results: list[Evaluated], config: Config) -> dict[str, JsonValue]:
    """Concrete checks for truth leakage, epoch bridging, and the analytic example."""
    detuned = next(result for result in results if result.fixture.name == "near_detuned")
    # Change every future sample after a fixed prefix and reproduce its outputs.
    cutoff = 2000
    changed = detuned.relation.copy()
    changed[cutoff:] = np.exp(1j * np.arange(changed.size - cutoff, dtype=float))
    repeated, _, _ = emit_forecasts(changed, detuned.valid, config)
    original_prefix = [row for row in detuned.forecasts if row.origin_index < cutoff]
    repeated_prefix = [row for row in repeated if row.origin_index < cutoff]
    prefix_equal = original_prefix == repeated_prefix
    gaps = next(result for result in results if result.fixture.name == "amplitude_gaps")
    no_bridge = all(
        bool(np.all(gaps.epochs[row.origin_index - config.history_samples + 1:
                                row.origin_index + 1] == row.epoch))
        for row in gaps.forecasts
    )
    zero_order = float(np.max(detuned.scores[:, 2]))
    drift_error = float(np.max(np.abs(detuned.scores[:, 5])))
    if (not prefix_equal or not no_bridge or gaps.different_epoch_targets == 0
            or zero_order > 1e-10 or drift_error > 1e-9):
        raise AssertionError("Finite-phase diagnostic guard failed")
    return {
        "prefix_forecasts_identical_after_future_replacement": prefix_equal,
        "amplitude_gap_histories_stay_in_one_epoch": no_bridge,
        "future_targets_in_different_epochs_are_excluded": gaps.different_epoch_targets > 0,
        "detuned_max_raw_concentration": zero_order,
        "detuned_max_prediction_error_rad": drift_error,
        "analytic_relation_detuning_hz": 0.25,
        "analytic_box_window_concentration": "abs(sin(pi*N*delta/fs)/(N*sin(pi*delta/fs))) = 0",
        "analytic_held_error_at_horizon_rad": 2.0 * np.pi * 0.25 * config.horizon_seconds,
    }


def plot_results(results: list[Evaluated], config: Config, output: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.0), layout="constrained")
    detuned = next(result for result in results if result.fixture.name == "near_detuned")
    axes[0, 0].plot(detuned.fixture.times, detuned.relation.real, label="Re exp(i relative phase)")
    axes[0, 0].axvspan(0.0, config.history_seconds, color="#a3be8c", alpha=0.2)
    axes[0, 0].set(xlim=(0.0, 8.0), ylim=(-1.1, 1.1), xlabel="Time (s)",
                   ylabel="Unit relation character", title="Predictable detuning averages to zero over 4 s")
    axes[0, 0].text(0.03, 0.08, "+0.25 Hz relation drift; no phase locking",
                    transform=axes[0, 0].transAxes, fontsize=9)
    labels = ["Locked", "Detuned", "Slow drift", "Slips", "Diffusion", "Gaps"]
    x = np.arange(len(results))
    raw = [np.median(result.scores[:, 2]) for result in results]
    detrended = [np.median(result.scores[:, 3]) for result in results]
    axes[0, 1].bar(x - 0.19, raw, 0.38, color="#597db7", label="Raw concentration")
    axes[0, 1].bar(x + 0.19, detrended, 0.38, color="#d69a4d", label="After past linear fit")
    axes[0, 1].set_xticks(x, labels, rotation=18)
    axes[0, 1].set(ylim=(0.0, 1.12), ylabel="Median past-window concentration",
                   title="A good past fit need not predict the future")
    axes[0, 1].legend(fontsize=8, loc="lower left")
    predicted = [np.sqrt(np.mean(result.scores[:, 5]**2)) for result in results]
    held = [np.sqrt(np.mean(result.scores[:, 6]**2)) for result in results]
    axes[1, 0].bar(x - 0.19, held, 0.38, color="#597db7", label="Hold latest phase")
    axes[1, 0].bar(x + 0.19, predicted, 0.38, color="#d69a4d", label="Past-fit rate forecast")
    axes[1, 0].set_xticks(x, labels, rotation=18)
    axes[1, 0].set(ylabel="Circular forecast RMSE (rad)",
                   title=f"Frozen predictions scored {config.horizon_seconds:g} s later")
    axes[1, 0].legend(fontsize=8, loc="upper left")
    gaps = next(result for result in results if result.fixture.name == "amplitude_gaps")
    ax = axes[1, 1]
    ax.plot(gaps.fixture.times, gaps.valid.astype(float), color="#597db7", label="Coefficient support")
    origins = [gaps.fixture.times[row.origin_index] for row in gaps.forecasts]
    ax.scatter(origins, np.full(len(origins), 0.75), s=6, color="#d69a4d", label="Forecast emitted")
    for a, b in ((10.0, 11.5), (20.0, 20.2), (30.0, 30.8)):
        ax.axvspan(a, b, alpha=0.18, color="gray")
        ax.axvspan(b, b + config.history_seconds, alpha=0.12, color="#d69a4d")
    ax.set(xlim=(6.0, 38.0), ylim=(-0.1, 1.3), xlabel="Time (s)", ylabel="Validity / availability",
           title="No fitted phase history spans an unsupported interval")
    ax.legend(fontsize=8, loc="upper center")
    fig.suptitle("Phase locking, predictable drift, and prediction failure remain separate measurements", fontsize=13)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    config = Config()
    results = [evaluate(fixture, config) for fixture in make_fixtures(config)]
    document: dict[str, JsonValue] = {
        "scope": "independent synthetic complex coefficient diagnostic; no PCM, Rust, learned selection, coupling-causation or perceptual validation",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "matplotlib": matplotlib.__version__},
        "config": config.to_json(),
        "checks": check_scope_guards(results, config),
        "limitations": [
            "One predeclared 3:-4 relation; no inference of integer ratio or rational rank.",
            "Past-fit residual concentration is not a confidence calibration or a forecast score.",
            "Overlapping forecast origins are not independent trials; no significance claims.",
            "Independent stationary oscillators may have perfectly predictable relations.",
            "Constant phase rotations and time shifts cannot be treated as universal magnitude nulls.",
            "Ordinary least squares is deliberately not robust to slips or phase diffusion.",
            "Future target validity affects reporting only, never forecast emission.",
        ],
        "fixtures": {result.fixture.name: summarize(result) for result in results},
    }
    (output / "finite-phase-relations.json").write_text(
        json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    plot_results(results, config, output / "finite-phase-relations.png")
    compact = {result.fixture.name: {
        "scored": len(result.scores),
        "raw": float(np.median(result.scores[:, 2])),
        "past_fit": float(np.median(result.scores[:, 3])),
        "forecast_rmse": float(np.sqrt(np.mean(result.scores[:, 5]**2))),
        "hold_rmse": float(np.sqrt(np.mean(result.scores[:, 6]**2))),
    } for result in results}
    print(json.dumps(compact, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
