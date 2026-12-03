#!/usr/bin/env python3
"""Synthetic unknown-mixture rhythm fixtures for standalone research (#343).

Sources are causal event/kernel processes, not the Fourier model used by the
competing estimators. Only ``times`` and ``observations`` may enter inference.
Truth arrays, construction labels and metadata are scoring/debugging evidence.
This module has no runtime, training, or canonical feature-extraction authority.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray


FloatArray: TypeAlias = NDArray[np.float64]
JsonValue: TypeAlias = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]

FIXTURE_NAMES = (
    "shared_3_4", "uncoupled_commensurate", "detuned_1pct", "detuned_8pct",
    "unrelated", "shared_drift", "shared_cubic", "shape_change", "channel_change",
    "additive_12", "additive_12_dense", "weak_fundamental", "absent_fundamental",
    "rank_one", "one_absent", "colored_noise",
)


@dataclass
class MixedFixture:
    name: str
    times: FloatArray
    observations: FloatArray
    metadata: dict[str, JsonValue]
    truth: dict[str, FloatArray]


@dataclass(frozen=True)
class PhaseLaw:
    """Positive monotone phase with exact analytic rate and duration-free inversion."""

    rate: float
    offset: float
    modulation_fraction: float = 0.0
    modulation_period: float = 56.0
    modulation_phase: float = 0.0
    cubic_curvature: float = 0.0

    def phase_at(self, time: float) -> float:
        if self.cubic_curvature:
            clipped = min(48.0, max(0.0, time))
            phase = self.rate * clipped + self.cubic_curvature / 6.0 * (
                (clipped - 24.0) ** 3 + 24.0 ** 3)
            endpoint_rate = self.rate + 0.5 * self.cubic_curvature * 24.0 ** 2
            return self.offset + phase + endpoint_rate * (time - clipped)
        omega = 2.0 * math.pi / self.modulation_period
        return self.offset + self.rate * (
            time + self.modulation_fraction / omega * (
                math.cos(self.modulation_phase) - math.cos(omega * time + self.modulation_phase)))

    def phase(self, times: FloatArray) -> FloatArray:
        if self.cubic_curvature:
            clipped = np.clip(times, 0.0, 48.0)
            phase = self.rate * clipped + self.cubic_curvature / 6.0 * (
                (clipped - 24.0) ** 3 + 24.0 ** 3)
            endpoint_rate = self.rate + 0.5 * self.cubic_curvature * 24.0 ** 2
            return self.offset + phase + endpoint_rate * (times - clipped)
        omega = 2.0 * math.pi / self.modulation_period
        return self.offset + self.rate * (
            times + self.modulation_fraction / omega * (
                math.cos(self.modulation_phase) - np.cos(omega * times + self.modulation_phase)))

    def rates(self, times: FloatArray) -> FloatArray:
        if self.cubic_curvature:
            return self.rate + 0.5 * self.cubic_curvature * (np.clip(times, 0.0, 48.0) - 24.0) ** 2
        omega = 2.0 * math.pi / self.modulation_period
        return self.rate * (1.0 + self.modulation_fraction * np.sin(
            omega * times + self.modulation_phase))

    def bounds(self) -> tuple[float, float]:
        if self.cubic_curvature:
            return self.rate, self.rate + 0.5 * self.cubic_curvature * 24.0 ** 2
        return self.rate * (1.0 - abs(self.modulation_fraction)), self.rate * (1.0 + abs(self.modulation_fraction))

    def invert(self, target: float) -> float:
        if not self.modulation_fraction and not self.cubic_curvature:
            return (target - self.offset) / self.rate
        lower_rate, upper_rate = self.bounds()
        delta = target - self.offset
        low, high = sorted((delta / lower_rate, delta / upper_rate))
        # The bracket depends on the target and global rate bounds, never on
        # requested clip duration. Identical events retain identical timestamps.
        for _ in range(72):
            middle = 0.5 * (low + high)
            if self.phase_at(middle) < target:
                low = middle
            else:
                high = middle
        return 0.5 * (low + high)


def _rng(seed: int, stream: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, stream]))


def _events(
    law: PhaseLaw, offsets: list[float], weights: list[float], stop: float,
    prehistory: float = 8.0,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    lower_phase, upper_phase = law.phase_at(-prehistory), law.phase_at(stop)
    events = []
    for cycle in range(math.floor(lower_phase) - 1, math.ceil(upper_phase) + 1):
        for offset, weight in zip(offsets, weights, strict=True):
            target = cycle + offset
            if lower_phase <= target < upper_phase:
                time = law.invert(target)
                if -prehistory <= time < stop:
                    events.append((time, weight, target))
    events.sort()
    if not events:
        empty = np.empty(0, dtype=np.float64)
        return empty.copy(), empty.copy(), empty.copy()
    values = np.asarray(events, dtype=np.float64)
    return values[:, 0], values[:, 1], values[:, 2]


def causal_pulse_signal(
    count: int, dt: float, event_times: FloatArray, event_weights: FloatArray,
    fast_tau: FloatArray, tail_fraction: FloatArray,
) -> FloatArray:
    """Sum positive causal two-decay kernels, truncated after 12 slow constants.

    Each event's *full* discrete kernel is computed before cropping to the clip.
    Its vector length therefore does not depend on requested duration, avoiding
    floating SIMD-tail differences in exact prefix comparisons.
    """
    signal = np.zeros(count, dtype=np.float64)
    for time, weight, tau, tail in zip(
        event_times, event_weights, fast_tau, tail_fraction, strict=True,
    ):
        if weight <= 0.0:
            continue
        slow_tau = 3.0 * float(tau)
        first = max(0, math.ceil(float(time) / dt))
        while first * dt < time:
            first += 1
        last = math.ceil((float(time) + 12.0 * slow_tau) / dt)
        if first >= count or last <= first:
            continue
        lags = np.arange(first, last, dtype=np.float64) * dt - time
        kernel = weight * ((1.0 - tail) * np.exp(-lags / tau) + tail * np.exp(-lags / slow_tau))
        visible_end = min(count, last)
        signal[first:visible_end] += kernel[:visible_end - first]
    return signal


def _colored_noise(seed: int, count: int, channels: int, dt: float, sd: float) -> FloatArray:
    rho = math.exp(-dt / 0.12)
    innovation_scale = sd * math.sqrt(1.0 - rho * rho)
    values = np.empty((count, channels), dtype=np.float64)
    for channel in range(channels):
        draws = _rng(seed, 1000 + channel).standard_normal(count)
        state = sd * draws[0]
        values[0, channel] = state
        for index in range(1, count):
            state = rho * state + innovation_scale * draws[index]
            values[index, channel] = state
    return values


def make_fixture(
    name: str, seed: int = 0, seconds: float = 48.0, dt: float = 1024 / 48000,
) -> MixedFixture:
    """Return six unknown mixtures of two event sources and independent OU noise.

    The exact-byte equivalent pair uses the same construction and random streams
    under two causal-origin labels. Those labels cannot be identifiable targets.
    Parameters/changes occur at fixed absolute times, not fractions of duration.
    """
    if name not in FIXTURE_NAMES:
        raise ValueError(f"Unknown fixture {name!r}; choose from {FIXTURE_NAMES}")
    if seed < 0 or not math.isfinite(seconds) or seconds <= 0 or not math.isfinite(dt) or dt <= 0:
        raise ValueError("Nonnegative seed and finite positive duration/cadence required")
    count = math.ceil(seconds / dt)
    padded_count = 256 * math.ceil(count / 256)
    padded_times = np.arange(padded_count, dtype=np.float64) * dt
    stop = padded_count * dt
    channels = 6
    canonical = "shared_3_4" if name == "uncoupled_commensurate" else name
    phase_offsets = _rng(seed, 10).uniform(0.10, 0.85, 2)
    laws = [PhaseLaw(2.4, float(phase_offsets[0])), PhaseLaw(3.2, float(phase_offsets[1]))]
    event_offsets = [[0.0], [0.0]]
    event_weights = [[1.0], [0.9]]
    source_amplitudes = [1.0, 1.0]
    nominal_orders = [3, 4]
    common_rate: float | None = 0.8
    common_modulation = 0.0
    common_cubic = 0.0
    exact_declared_relation = True
    ambiguity = []
    interpretation = "Exact 3:4 phase trajectories; causal coupling is not identifiable from observations."
    if canonical in ("detuned_1pct", "detuned_8pct"):
        detuning = 0.01 if canonical == "detuned_1pct" else 0.08
        laws[1] = PhaseLaw(3.2 * (1.0 + detuning), float(phase_offsets[1]))
        exact_declared_relation = False
        interpretation = "Declared 3:4 relation is detuned; no claim excludes arbitrarily high rational orders."
    elif canonical == "unrelated":
        laws = [PhaseLaw(2.4, float(phase_offsets[0]), 0.04, 31.0, 0.2),
                PhaseLaw(3.47, float(phase_offsets[1]), 0.055, 19.0, 1.3)]
        common_rate = None
        nominal_orders = []
        exact_declared_relation = False
        interpretation = "Separate changing trajectories; no shared constant integer-order relation is constructed."
    elif canonical == "shared_drift":
        common_modulation = 0.08
        laws = [PhaseLaw(2.4, float(phase_offsets[0]), 0.08, 56.0),
                PhaseLaw(3.2, float(phase_offsets[1]), 0.08, 56.0)]
    elif canonical == "shared_cubic":
        common_cubic = 0.0012
        laws = [PhaseLaw(2.4, float(phase_offsets[0]), cubic_curvature=3 * common_cubic),
                PhaseLaw(3.2, float(phase_offsets[1]), cubic_curvature=4 * common_cubic)]
        ambiguity.append("quadratic_phase_misspecification_can_favor_multiple_fitted_trajectories")
        interpretation = "Exact shared cubic phase in0–48s; a quadratic model's loss does not identify independent timing."
    elif canonical in ("additive_12", "additive_12_dense"):
        common_rate = 0.32
        dense_order = 12 if canonical == "additive_12" else 36
        nominal_orders = [1, dense_order]
        phrase_offset = float(phase_offsets[0])
        laws = [PhaseLaw(common_rate, phrase_offset),
                PhaseLaw(dense_order * common_rate, dense_order * phrase_offset)]
        event_offsets = [[slot / 12 for slot in [0, 2, 5, 7, 9]], [0.0]]
        event_weights = [[1.0, 0.83, 0.96, 0.88, 0.92], [0.45 if dense_order == 12 else 0.30]]
        ambiguity.append("single_periodic_accent_template_and_integer_related_components_are_observationally_compatible")
        interpretation = "Constructed12-eighth sequential accents plus a uniform pulse train; not simultaneous5:7 oscillators."
    elif canonical in ("weak_fundamental", "absent_fundamental"):
        event_offsets[0] = [0.0, 0.5]
        event_weights[0] = [1.0, 0.96 if canonical == "weak_fundamental" else 1.0]
        ambiguity.append("half_cycle_alias_of_source0")
        interpretation = "Source0 nominal clock has weak/absent fundamental; its double-rate representation is a valid alias."
    elif canonical == "rank_one":
        ambiguity.append("noiseless_channel_mixture_rank_one")
        interpretation = "Both sources present but channel diversity cannot separate them."
    elif canonical == "one_absent":
        source_amplitudes[1] = 0.0
        ambiguity.append("source1_clock_is_unobserved")
        interpretation = "A second latent clock is defined but emits no events; its recovery cannot be required."
    elif canonical == "colored_noise":
        source_amplitudes = [0.0, 0.0]
        common_rate = None
        nominal_orders = []
        exact_declared_relation = False
        ambiguity.append("no_observed_periodic_sources")
        interpretation = "Only independent channel-wise colored noise and constant offsets are observed."

    phases = np.column_stack([law.phase(padded_times) for law in laws])
    rates = np.column_stack([law.rates(padded_times) for law in laws])
    latent = np.zeros((padded_count, 2), dtype=np.float64)
    truth: dict[str, FloatArray] = {}
    for source, law in enumerate(laws):
        if source_amplitudes[source] == 0.0:
            times = weights = targets = np.empty(0, dtype=np.float64)
        else:
            times, weights, targets = _events(law, event_offsets[source], event_weights[source], stop)
        tau = np.full(times.size, [0.065, 0.090][source], dtype=np.float64)
        tails = np.full(times.size, 0.18, dtype=np.float64)
        if canonical == "additive_12_dense" and source == 1:
            tau[:] = 0.022
            tails[:] = 0.12
        elif canonical == "additive_12" and source == 1:
            tau[:] = 0.050
        if canonical == "shape_change":
            blend = np.clip((times - 22.0) / 4.0, 0.0, 1.0)
            tau *= 1.0 + (1.6 if source == 0 else -0.55) * blend
            tails += (0.22 if source == 0 else 0.05) * blend
            # An abrupt amplitude step is independent of clip duration.
            weights = weights * np.where(times < 30.0, 1.0, [0.65, 1.35][source])
        latent[:, source] = causal_pulse_signal(
            padded_count, dt, times, weights * source_amplitudes[source], tau, tails,
        )
        visible = times < seconds
        truth[f"event_times_source{source}"] = times[visible].copy()
        truth[f"event_weights_source{source}"] = weights[visible].copy()
        truth[f"event_phase_targets_source{source}"] = targets[visible].copy()
        truth[f"event_fast_tau_source{source}"] = tau[visible].copy()

    scales = np.exp(_rng(seed, 20).uniform(-0.60, 0.60, channels))
    weights0 = _rng(seed, 21).uniform(0.12, 1.0, (channels, 2))
    weights0 /= np.sqrt(np.sum(weights0 ** 2, axis=0, keepdims=True))
    if canonical == "rank_one":
        weights0[:, 1] = 0.8 * weights0[:, 0]
    weights1 = weights0.copy()
    blend = np.zeros(padded_count, dtype=np.float64)
    if canonical == "channel_change":
        weights1 = _rng(seed, 22).uniform(0.12, 1.0, (channels, 2))
        weights1 /= np.sqrt(np.sum(weights1 ** 2, axis=0, keepdims=True))
        blend = np.clip((padded_times - 22.0) / 4.0, 0.0, 1.0)
    mixing = np.empty((padded_count, channels, 2), dtype=np.float64)
    signal = np.zeros((padded_count, channels), dtype=np.float64)
    for channel in range(channels):
        for source in range(2):
            mixing[:, channel, source] = scales[channel] * (
                weights0[channel, source] + blend * (weights1[channel, source] - weights0[channel, source]))
        signal[:, channel] = (mixing[:, channel, 0] * latent[:, 0] +
                              mixing[:, channel, 1] * latent[:, 1])
    noise_sd = 0.16 if canonical == "colored_noise" else 0.035
    noise = _colored_noise(seed, padded_count, channels, dt, noise_sd) * scales[None, :]
    baseline = 0.12 * scales
    observations = signal + noise + baseline[None, :]
    truth.update({
        "source_phase_turns": phases[:count].copy(),
        "source_rate_hz": rates[:count].copy(),
        "source_signals": latent[:count].copy(),
        "source_present": np.asarray([float(a > 0) for a in source_amplitudes]),
        "mixing": mixing[:count].copy(), "channel_scales": scales.copy(),
        "noiseless_observations": signal[:count].copy(),
        "noise": noise[:count].copy(), "baseline": baseline.copy(),
    })
    if common_rate is not None:
        common = PhaseLaw(common_rate, 0.0, common_modulation, 56.0, cubic_curvature=common_cubic)
        truth["reference_common_phase_turns"] = common.phase(padded_times[:count])
        truth["reference_common_rate_hz"] = common.rates(padded_times[:count])
    equivalent_pair = name in ("shared_3_4", "uncoupled_commensurate")
    metadata: dict[str, JsonValue] = {
        "schema": "mixed-rhythm-fixture/1", "name": name, "seed": seed,
        "seconds": seconds, "dt": dt, "sample_count": count, "channel_count": channels,
        "source_kind": "synthetic event trains with causal positive two-exponential kernels",
        "kernel_slow_fast_tau_ratio": 3.0, "kernel_cutoff_slow_constants": 12.0,
        "prehistory_seconds": 8.0, "noise_kind": "independent stationary OU per channel",
        "noise_correlation_seconds": 0.12, "noise_stationary_sd_before_channel_scale": noise_sd,
        "fixed_channel_scales": [float(x) for x in scales],
        "source_present": [a > 0 for a in source_amplitudes],
        "nominal_orders": nominal_orders,
        "declared_relation_exact": exact_declared_relation,
        "base_reference_common_rate_hz": common_rate,
        "source_rate_bounds_hz": [[float(v) for v in law.bounds()] for law in laws],
        "source_phase_laws": [asdict(law) for law in laws],
        "event_pattern_phase_offsets": event_offsets,
        "event_pattern_weights": event_weights,
        "sampling_nyquist_hz": 0.5 / dt,
        "initial_noiseless_mixing_rank": int(np.linalg.matrix_rank(
            weights0[:, np.asarray(source_amplitudes) > 0])) if any(source_amplitudes) else 0,
        "causal_origin_identifiable": False,
        "observational_equivalence_group": "shared_3_4__uncoupled_commensurate" if equivalent_pair else None,
        "construction_label": "uncoupled exactly commensurate generators" if name == "uncoupled_commensurate" else name,
        "identifiability_cautions": ambiguity,
        "interpretation": interpretation,
        "change_times_seconds": [22.0, 26.0, 30.0] if canonical == "shape_change" else (
            [22.0, 26.0] if canonical == "channel_change" else []),
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "score_inspiration": (
            "The supplied Schism MIDI audit motivated slots0,2,5,7,9 of12. "
            "No MIDI excerpt, notes, velocities or performance timings are used; all timing is constructed."
        ) if canonical.startswith("additive_12") else None,
        "uses_midi_excerpt": False,
        "inference_contract": "Pass only times and observations; all metadata/truth is withheld from fitting and selection.",
    }
    return MixedFixture(name, padded_times[:count].copy(), observations[:count].copy(), metadata, truth)


def transform_channels(
    fixture: MixedFixture, permutation: list[int], scales: list[float],
) -> MixedFixture:
    """Apply a known invertible channel nuisance transform for external checks."""
    channels = fixture.observations.shape[1]
    if sorted(permutation) != list(range(channels)) or len(scales) != channels:
        raise ValueError("Permutation and scale vector must cover each channel once")
    if any(not math.isfinite(scale) or scale <= 0 for scale in scales):
        raise ValueError("Channel scales must be finite and positive")
    gains = np.asarray(scales, dtype=np.float64)
    observations = fixture.observations[:, permutation] * gains[None, :]
    truth = {key: values.copy() for key, values in fixture.truth.items()}
    truth["mixing"] = fixture.truth["mixing"][:, permutation, :] * gains[None, :, None]
    for key in ("noiseless_observations", "noise"):
        truth[key] = fixture.truth[key][:, permutation] * gains[None, :]
    for key in ("baseline", "channel_scales"):
        truth[key] = fixture.truth[key][permutation] * gains
    metadata = dict(fixture.metadata)
    metadata["channel_transform"] = {"permutation": permutation, "positive_scales": scales}
    metadata["fixed_channel_scales"] = [float(x) for x in truth["channel_scales"]]
    return MixedFixture(fixture.name, fixture.times.copy(), observations, metadata, truth)


if __name__ == "__main__":
    # An inventory is enough for a quick executable smoke check; full matrices
    # and fitted-model outputs are produced by the separate experiment runner.
    print(json.dumps({"fixtures": list(FIXTURE_NAMES),
                      "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}, indent=2))
