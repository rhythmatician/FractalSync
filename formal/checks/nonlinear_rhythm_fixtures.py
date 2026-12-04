#!/usr/bin/env python3
"""Constructed timing and waveform controls for standalone research (#343).

This increment separates polynomial timing from phase-coordinate waveform
stationarity and physical-time pulse decay. Only times and observations may
enter inference. Metadata and truth arrays remain post-replay diagnostics.
The two finite-Fourier fixtures are explicitly matched mechanics controls;
the other sources are positive event/kernel processes, not fitted Fourier sums.
This module has no runtime, training, or canonical feature authority.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from mixed_rhythm_fixtures import (
    FloatArray, JsonValue, MixedFixture, _colored_noise, _rng,
    causal_pulse_signal, transform_channels,
)


FIXTURE_NAMES = (
    "common_quadratic_phase", "common_quadratic_physical",
    "common_cubic_phase", "common_cubic_physical",
    "common_cubic_phase_shape_change", "common_cubic_physical_shape_change",
    "common_cubic_phase_mixing_change", "common_cubic_physical_mixing_change",
    "separate_cubic_phase", "separate_cubic_physical",
    "detuned_1pct_phase", "detuned_8pct_phase", "colored_noise",
    "commensurate_cubic_phase", "common_quadratic_fourier", "common_cubic_fourier",
)
AUXILIARY_FIXTURE_NAMES = ("stationary_phase", "stationary_physical")
EQUIVALENT_FIXTURES = ("common_cubic_phase", "commensurate_cubic_phase")


@dataclass(frozen=True)
class PolynomialPhaseLaw:
    """Integrated cubic phase on fixed 0--48 s, with positive-rate continuation.

    The rate is ``rate + slope*(t-24) + curvature*(t-24)**2/2`` inside
    that fixed domain. Outside it the endpoint rate is continued constantly.
    ``offset`` is phase at time zero. The domain never depends on clip duration.
    """

    rate: float
    offset: float
    slope: float = 0.0
    curvature: float = 0.0

    def __post_init__(self) -> None:
        if any(not math.isfinite(x) for x in (self.rate, self.offset, self.slope, self.curvature)):
            raise ValueError("Phase-law coefficients must be finite")
        if self.bounds()[0] <= 0.0:
            raise ValueError("Phase law must have strictly positive rate")

    def rate_at(self, time: float) -> float:
        x = min(48.0, max(0.0, time)) - 24.0
        return self.rate + self.slope * x + 0.5 * self.curvature * x * x

    def phase_at(self, time: float) -> float:
        clipped = min(48.0, max(0.0, time))
        x = clipped - 24.0
        phase = (self.rate * clipped + 0.5 * self.slope * (x * x - 24.0 ** 2)
                 + self.curvature / 6.0 * (x ** 3 + 24.0 ** 3))
        return self.offset + phase + self.rate_at(clipped) * (time - clipped)

    def phase(self, times: FloatArray) -> FloatArray:
        clipped = np.clip(times, 0.0, 48.0)
        x = clipped - 24.0
        phase = (self.rate * clipped + 0.5 * self.slope * (x * x - 24.0 ** 2)
                 + self.curvature / 6.0 * (x ** 3 + 24.0 ** 3))
        return self.offset + phase + self.rates(clipped) * (times - clipped)

    def rates(self, times: FloatArray) -> FloatArray:
        x = np.clip(times, 0.0, 48.0) - 24.0
        return self.rate + self.slope * x + 0.5 * self.curvature * x * x

    def bounds(self) -> tuple[float, float]:
        points = [-24.0, 24.0]
        if self.curvature:
            vertex = -self.slope / self.curvature
            if -24.0 < vertex < 24.0:
                points.append(vertex)
        values = [self.rate + self.slope * x + 0.5 * self.curvature * x * x for x in points]
        return min(values), max(values)

    def invert(self, target: float) -> float:
        if not self.slope and not self.curvature:
            return (target - self.offset) / self.rate
        lower_rate, upper_rate = self.bounds()
        delta = target - self.offset
        low, high = sorted((delta / lower_rate, delta / upper_rate))
        # The target and global rate bounds fix this bracket, independently of
        # clip length. The same event always has exactly the same timestamp.
        for _ in range(72):
            middle = 0.5 * (low + high)
            if self.phase_at(middle) < target:
                low = middle
            else:
                high = middle
        return 0.5 * (low + high)


def event_times(law: PolynomialPhaseLaw, stop: float, prehistory: float = 8.0) -> tuple[FloatArray, FloatArray]:
    lower, upper = law.phase_at(-prehistory), law.phase_at(stop)
    events = []
    for target in range(math.ceil(lower), math.ceil(upper)):
        time = law.invert(float(target))
        if -prehistory <= time < stop:
            events.append((time, float(target)))
    if not events:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    values = np.asarray(events, dtype=np.float64)
    return values[:, 0], values[:, 1]


def phase_kernel(phase: FloatArray, fast_tau_turns: float, tail_fraction: float) -> FloatArray:
    """Exact periodic sum of positive causal exponential kernels in phase age.

    With r = phase modulo one, sum exp(-(r+k)/tau), k>=0, is the geometric
    expression below. It includes the complete infinite past and is exactly
    phase-stationary for fixed parameters. No Fourier generation is involved.
    """
    if not math.isfinite(fast_tau_turns) or fast_tau_turns <= 0.0:
        raise ValueError("Positive finite phase decay required")
    if not math.isfinite(tail_fraction) or not 0.0 <= tail_fraction <= 1.0:
        raise ValueError("Tail fraction must be in [0, 1]")
    age = np.remainder(phase, 1.0)
    slow_tau = 3.0 * fast_tau_turns
    fast = np.exp(-age / fast_tau_turns) / (-math.expm1(-1.0 / fast_tau_turns))
    slow = np.exp(-age / slow_tau) / (-math.expm1(-1.0 / slow_tau))
    return (1.0 - tail_fraction) * fast + tail_fraction * slow


def smooth_change(times: FloatArray) -> FloatArray:
    """C1 raised-cosine transition at fixed times 16--32 s."""
    position = np.clip((times - 16.0) / 16.0, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(math.pi * position)


def _source_laws(canonical: str, offsets: FloatArray) -> tuple[list[PolynomialPhaseLaw], PolynomialPhaseLaw | None, str]:
    common: PolynomialPhaseLaw | None
    if canonical.startswith("common_quadratic"):
        common = PolynomialPhaseLaw(0.8, 0.0, slope=0.0075)
        timing = "common_quadratic"
    elif canonical.startswith("common_cubic"):
        common = PolynomialPhaseLaw(0.8, 0.0, curvature=0.0012)
        timing = "common_cubic"
    elif canonical.startswith("separate_cubic"):
        return [PolynomialPhaseLaw(2.4, float(offsets[0]), curvature=0.0036),
                PolynomialPhaseLaw(3.68, float(offsets[1]), curvature=-0.0024)], None, "separate_cubic"
    elif canonical.startswith("detuned"):
        detuning = 0.01 if canonical.startswith("detuned_1pct") else 0.08
        return [PolynomialPhaseLaw(2.4, float(offsets[0])),
                PolynomialPhaseLaw(3.2 * (1.0 + detuning), float(offsets[1]))], None, "stationary_detuned"
    else:
        common = PolynomialPhaseLaw(0.8, 0.0)
        timing = "stationary_common"
    laws = [PolynomialPhaseLaw(order * common.rate, float(offsets[source]),
                               order * common.slope, order * common.curvature)
            for source, order in enumerate((3, 4))]
    return laws, common, timing


def make_fixture(
    name: str, seed: int = 43, seconds: float = 48.0, dt: float = 1024 / 48000,
) -> MixedFixture:
    """Build a controlled six-channel mixture without exposing truth to inference.

    AUXILIARY_FIXTURE_NAMES exist only for a stationary kernel equivalence test;
    they are excluded from the sixteen-fixture benchmark menu.
    """
    if name not in FIXTURE_NAMES + AUXILIARY_FIXTURE_NAMES:
        raise ValueError(f"Unknown nonlinear fixture {name!r}")
    if seed < 0 or not math.isfinite(seconds) or seconds <= 0.0 or not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("Nonnegative seed and finite positive duration/cadence required")
    count = math.ceil(seconds / dt)
    padded_count = 256 * math.ceil(count / 256)
    times = np.arange(padded_count, dtype=np.float64) * dt
    stop = padded_count * dt
    canonical = "common_cubic_phase" if name == "commensurate_cubic_phase" else name
    offsets = _rng(seed, 10).uniform(0.10, 0.85, 2)
    laws, common, timing = _source_laws(canonical, offsets)
    coordinate = "fourier" if canonical.endswith("fourier") else (
        "physical_time" if "physical" in canonical else "phase")
    change = "shape" if canonical.endswith("shape_change") else (
        "mixing" if canonical.endswith("mixing_change") else "none")
    presence = np.ones(2, dtype=np.float64)
    if canonical == "colored_noise":
        common = None
        timing = "no_observed_sources"
        coordinate = "none"
        presence[:] = 0.0

    phases = np.column_stack([law.phase(times) for law in laws])
    rates = np.column_stack([law.rates(times) for law in laws])
    sources = np.zeros((padded_count, 2), dtype=np.float64)
    shape_blend = smooth_change(times) if change == "shape" else np.zeros(padded_count)
    mix_blend = smooth_change(times) if change == "mixing" else np.zeros(padded_count)
    nominal_rates = [2.4, 3.2]
    physical_tau = [0.065, 0.090]
    alternate_tau = [0.130, 0.045]
    tail_fractions = [0.18, 0.18]
    alternate_tails = [0.36, 0.30]
    event_weights = [1.0, 0.9]
    fourier_amplitudes = np.asarray([0.50, 0.24, 0.12, 0.06], dtype=np.float64)
    fourier_phases = np.column_stack([
        _rng(seed, 30 + source).uniform(-math.pi, math.pi, 4) for source in range(2)
    ])
    truth: dict[str, FloatArray] = {}
    for source, law in enumerate(laws):
        if presence[source]:
            events, targets = event_times(law, stop)
        else:
            events, targets = np.empty(0), np.empty(0)
        if coordinate == "fourier":
            values = np.full(padded_count, 1.10, dtype=np.float64)
            for harmonic in range(1, 5):
                values += fourier_amplitudes[harmonic - 1] * np.cos(
                    2.0 * math.pi * harmonic * phases[:, source] + fourier_phases[harmonic - 1, source])
            sources[:, source] = event_weights[source] * values
        elif coordinate == "phase":
            initial = phase_kernel(phases[:, source], nominal_rates[source] * physical_tau[source], tail_fractions[source])
            if change == "shape":
                alternate = phase_kernel(phases[:, source], nominal_rates[source] * alternate_tau[source], alternate_tails[source])
                initial = initial + shape_blend * (alternate - initial)
            sources[:, source] = event_weights[source] * initial
        elif coordinate == "physical_time":
            weights = np.full(events.size, event_weights[source], dtype=np.float64)
            initial = causal_pulse_signal(
                padded_count, dt, events, weights,
                np.full(events.size, physical_tau[source]), np.full(events.size, tail_fractions[source]),
            )
            if change == "shape":
                alternate = causal_pulse_signal(
                    padded_count, dt, events, weights,
                    np.full(events.size, alternate_tau[source]), np.full(events.size, alternate_tails[source]),
                )
                initial = initial + shape_blend * (alternate - initial)
            sources[:, source] = initial
        visible = events < seconds
        truth[f"event_times_source{source}"] = events[visible].copy()
        truth[f"event_phase_targets_source{source}"] = targets[visible].copy()

    channel_count = 6
    scales = np.exp(_rng(seed, 20).uniform(-0.60, 0.60, channel_count))
    initial_mixing = _rng(seed, 21).uniform(0.12, 1.0, (channel_count, 2))
    initial_mixing /= np.sqrt(np.sum(initial_mixing ** 2, axis=0, keepdims=True))
    final_mixing = initial_mixing.copy()
    if change == "mixing":
        final_mixing = _rng(seed, 22).uniform(0.12, 1.0, (channel_count, 2))
        final_mixing /= np.sqrt(np.sum(final_mixing ** 2, axis=0, keepdims=True))
    mixing = np.empty((padded_count, channel_count, 2), dtype=np.float64)
    signal = np.zeros((padded_count, channel_count), dtype=np.float64)
    for channel in range(channel_count):
        for source in range(2):
            mixing[:, channel, source] = scales[channel] * (
                initial_mixing[channel, source]
                + mix_blend * (final_mixing[channel, source] - initial_mixing[channel, source]))
        signal[:, channel] = mixing[:, channel, 0] * sources[:, 0] + mixing[:, channel, 1] * sources[:, 1]
    noise_sd = 0.16 if canonical == "colored_noise" else 0.035
    noise = _colored_noise(seed, padded_count, channel_count, dt, noise_sd) * scales[None, :]
    baseline = 0.12 * scales
    observations = signal + noise + baseline[None, :]
    truth.update({
        "source_phase_turns": phases[:count].copy(), "source_rate_hz": rates[:count].copy(),
        "source_signals": sources[:count].copy(), "source_present": presence,
        "source_phase_offsets": offsets.copy(), "mixing": mixing[:count].copy(),
        "channel_scales": scales.copy(), "noiseless_observations": signal[:count].copy(),
        "noise": noise[:count].copy(), "baseline": baseline.copy(),
        "shape_blend": shape_blend[:count].copy(), "mixing_blend": mix_blend[:count].copy(),
    })
    if common is not None:
        truth["reference_common_phase_turns"] = common.phase(times[:count])
        truth["reference_common_rate_hz"] = common.rates(times[:count])
    if coordinate == "fourier":
        truth["fourier_amplitudes"] = fourier_amplitudes.copy()
        truth["fourier_phases"] = fourier_phases.copy()

    cautions = [
        "predictive_representations_do_not_identify_causal_coupling",
        "integer_related_waveforms_also_have_a_single_periodic_template_representation",
    ]
    if coordinate == "physical_time" and timing != "stationary_common":
        cautions.append("fixed_physical_time_kernels_change_shape_in_phase_coordinates_during_tempo_change")
    if coordinate in ("phase", "physical_time"):
        cautions.append("event_kernel_waveforms_have_more_than_four_harmonics")
    if change != "none":
        cautions.append("smooth_nuisance_change_is_not_exactly_affine_over_all_windows")
    if timing == "stationary_detuned":
        cautions.append("detuning_from_3_4_does_not_exclude_another_rational_description")
    if canonical == "colored_noise":
        cautions.append("latent_phase_arrays_are_unobserved_when_both_sources_are_absent")
    source_path = Path(__file__)
    dependency = source_path.with_name("mixed_rhythm_fixtures.py")
    metadata: dict[str, JsonValue] = {
        "schema": "nonlinear-rhythm-fixture/1", "name": name, "seed": seed,
        "seconds": seconds, "dt": dt, "sample_count": count, "channel_count": channel_count,
        "benchmark_fixture": name in FIXTURE_NAMES,
        "factors": {"timing": timing, "waveform_coordinate": coordinate, "nuisance_change": change},
        "source_kind": "positive finite Fourier sum" if coordinate == "fourier" else "positive causal event kernels",
        "fourier_mechanics_control": coordinate == "fourier", "fourier_harmonics_per_source": 4 if coordinate == "fourier" else None,
        "fourier_source_dc": 1.10 if coordinate == "fourier" else None,
        "fourier_amplitudes_before_source_weight": fourier_amplitudes.tolist() if coordinate == "fourier" else None,
        "nominal_orders": [3, 4] if common is not None else [],
        "declared_relation_exact": common is not None,
        "source_phase_laws": [asdict(law) for law in laws],
        "source_rate_bounds_hz": [list(law.bounds()) for law in laws],
        "phase_polynomial_domain_seconds": [0.0, 48.0], "phase_continuation": "constant positive endpoint rate",
        "physical_fast_tau_seconds": physical_tau, "alternate_physical_fast_tau_seconds": alternate_tau,
        "phase_fast_tau_turns": [nominal_rates[i] * physical_tau[i] for i in range(2)],
        "alternate_phase_fast_tau_turns": [nominal_rates[i] * alternate_tau[i] for i in range(2)],
        "kernel_tail_fractions": tail_fractions, "alternate_kernel_tail_fractions": alternate_tails,
        "kernel_slow_fast_tau_ratio": 3.0, "physical_kernel_cutoff_slow_constants": 12.0,
        "physical_kernel_prehistory_seconds": 8.0, "phase_kernel_history": "exact infinite-past geometric sum",
        "shape_change_semantics": "pointwise convex crossfade of two rendered fixed-parameter sources",
        "smooth_change_seconds": [16.0, 32.0] if change != "none" else [],
        "smooth_change_profile": "raised cosine, constant outside transition" if change != "none" else None,
        "paired_control_design": "same seed shares offsets, initial mixing, channel scales and noise across fixtures",
        "noise_kind": "independent stationary OU per channel", "noise_correlation_seconds": 0.12,
        "noise_stationary_sd_before_channel_scale": noise_sd,
        "fixed_channel_scales": scales.tolist(), "source_present": [bool(x) for x in presence],
        "sampling_nyquist_hz": 0.5 / dt,
        "maximum_fourier_frequency_hz": max(law.bounds()[1] for law in laws) * 4 if coordinate == "fourier" else None,
        "causal_origin_identifiable": False,
        "observational_equivalence_group": "common_cubic_phase__commensurate_cubic_phase" if name in EQUIVALENT_FIXTURES else None,
        "construction_label": "separately programmed commensurate trajectories" if name == "commensurate_cubic_phase" else name,
        "identifiability_cautions": cautions,
        "generator_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "dependency_sha256": {dependency.name: hashlib.sha256(dependency.read_bytes()).hexdigest()},
        "uses_midi_excerpt": False,
        "inference_contract": "Pass only times and observations; withhold all labels, metadata and truth from fitting and selection.",
    }
    return MixedFixture(name, times[:count].copy(), observations[:count].copy(), metadata, truth)


if __name__ == "__main__":
    print(json.dumps({"fixtures": list(FIXTURE_NAMES), "auxiliary_mechanics_fixtures": list(AUXILIARY_FIXTURE_NAMES),
                      "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}, indent=2))
