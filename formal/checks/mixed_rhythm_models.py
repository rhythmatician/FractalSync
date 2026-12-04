"""Offline mixed-channel rhythm forecasts, without supplied channel roles.

Models predict observed channels; their coefficients are not identified physical
sources. A commensurate pair and one periodic waveform can be observationally
equivalent. Forecast preference never establishes causal clock coupling.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
from math import gcd
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.signal import find_peaks

FloatArray = NDArray[np.float64]
Family = Literal["pulse", "periodic", "shared_pair", "two_phase"]
TAU = 2.0 * np.pi


@dataclass(frozen=True)
class ModelConfig:
    train_seconds: float = 12.0
    validation_seconds: float = 3.0
    horizon_seconds: float = 1.0
    stride_seconds: float = 2.0
    harmonics: int = 2
    template_harmonics: tuple[int, ...] = (14, 36)
    source_bounds: tuple[float, float] = (0.5, 6.0)
    base_bounds: tuple[float, float] = (0.25, 2.0)
    relative_chirp_bound: float = 0.025
    maximum_frequency: float = 20.0
    ridge_per_sample: float = 0.001
    spectral_peaks: int = 14
    seed_budget: int = 5
    refine_budget: int = 2
    optimizer_iterations: int = 70
    history_blocks: int = 6
    minimum_history_blocks: int = 3
    ar_order: int = 12
    baseline_gain: float = 0.20
    additional_phase_gain: float = 0.10
    ablation_gain: float = 0.05
    consistent_fraction: float = 2.0/3.0
    minimum_base_cycles: float = 3.0
    numerical_loss_floor: float = 1e-12


RATIOS = tuple((p, q) for q in range(2, 8) for p in range(1, q)
               if gcd(p, q) == 1 and (p > 1 or q <= 4))
FAMILIES: tuple[Family, ...] = ("pulse", "periodic", "shared_pair", "two_phase")


@dataclass(frozen=True)
class WaveSpec:
    family: Family
    orders: tuple[tuple[int, ...], ...]
    ratio: tuple[int, int] | None = None


@dataclass
class WaveFit:
    spec: WaveSpec
    parameters: FloatArray
    coefficients: FloatArray
    center: float
    mean: FloatArray
    scale: FloatArray
    objective: float
    validation_loss: float
    rank: int
    condition: float
    converged: bool
    alias_losses: list[dict]

    def predict(self, times: FloatArray) -> FloatArray:
        matrix, _ = design(times - self.center, self.spec, self.parameters)
        return self.mean + (matrix @ self.coefficients) * self.scale

    def record(self, train_times: FloatArray, future_times: FloatArray) -> dict:
        extent = np.array([train_times[0], future_times[-1]]) - self.center
        rates = [self.parameters[2*j] * (1 + self.parameters[2*j+1] * extent)
                 for j in range(len(self.spec.orders))]
        maximum = max(float(np.max(r)) * max(h)
                      for r, h in zip(rates, self.spec.orders))
        phase_span = [float(self.parameters[2*j] * (
            train_times[-1] - train_times[0] + .5 * self.parameters[2*j+1] *
            ((train_times[-1] - self.center)**2 - (train_times[0] - self.center)**2)))
                      for j in range(len(self.spec.orders))]
        energy = []
        offset = 1
        for orders in self.spec.orders:
            width = 2*len(orders)
            beta = self.coefficients[offset:offset+width].reshape(len(orders), 2, -1)
            energy.append(np.mean(np.sum(beta*beta, axis=1), axis=1).tolist())
            offset += width
        return {
            "family": self.spec.family, "ratio": self.spec.ratio,
            "orders": self.spec.orders, "parameters": self.parameters.tolist(),
            "coefficients": self.coefficients.tolist(),
            "training_mean": self.mean.tolist(), "training_scale": self.scale.tolist(),
            "center_seconds": self.center, "training_objective": self.objective,
            "validation_loss": self.validation_loss,
            "columns": self.coefficients.shape[0], "rank": self.rank,
            "condition_number": self.condition, "optimizer_success": self.converged,
            "maximum_modeled_frequency": maximum, "observed_base_cycles": phase_span,
            "at_least_three_base_cycles": min(phase_span) >= 3.0,
            "standardized_harmonic_coefficient_energy": energy,
            "competing_validation_aliases": self.alias_losses,
        }


def validate_observations(times: FloatArray, values: FloatArray) -> float:
    if times.ndim != 1 or values.ndim != 2 or len(times) != len(values):
        raise ValueError("Expected times[N] and observations[N,C]")
    if len(times) < 32 or values.shape[1] == 0:
        raise ValueError("Insufficient observations")
    if not np.isfinite(times).all() or not np.isfinite(values).all():
        raise ValueError("Observations must be finite")
    steps = np.diff(times)
    # A fixed available prefix determines cadence. Taking a median over the
    # whole clip lets appended future timestamps perturb a half-hop rounding
    # tie and change an already issued forecast.
    dt = float((times[16]-times[0])/16)
    if dt <= 0 or not np.allclose(steps, dt, atol=1e-9, rtol=1e-6):
        raise ValueError("This research comparator requires regular, increasing times")
    return dt


def hop_count(seconds: float, dt: float) -> int:
    """Nearest hop, half up, with a declared 1e-8-hop floating tie allowance."""
    count = int(np.floor(seconds/dt + .5 + 1e-8))
    if count < 1:
        raise ValueError("Configured intervals must contain at least one hop")
    return count


def design(t: FloatArray, spec: WaveSpec, parameters: FloatArray
           ) -> tuple[FloatArray, list[tuple[FloatArray, FloatArray]]]:
    """A quadratic phase in turns; each group has its own f and relative slope."""
    columns = [np.ones(len(t))]
    derivatives: list[tuple[FloatArray, FloatArray]] = []
    for j, orders in enumerate(spec.orders):
        f, d = parameters[2*j:2*j+2]
        base = f * (t + 0.5*d*t*t)
        harmonics = np.asarray(orders, dtype=np.float64)
        angles = TAU * base[:, None] * harmonics[None, :]
        block = np.stack((np.cos(angles), np.sin(angles)), axis=2).reshape(len(t), -1)
        columns.extend(block.T)
        derivatives.append((TAU*(t + .5*d*t*t)[:, None]*harmonics,
                            TAU*(.5*f*t*t)[:, None]*harmonics))
    return np.column_stack(columns), derivatives


def profile(t: FloatArray, y: FloatArray, spec: WaveSpec, parameters: FloatArray,
            config: ModelConfig) -> tuple[float, FloatArray, FloatArray, FloatArray]:
    matrix, derivatives = design(t, spec, parameters)
    penalty = config.ridge_per_sample * len(t)
    gram = matrix.T @ matrix
    diagonal = np.diag_indices_from(gram)
    gram[diagonal] += penalty
    gram[0, 0] -= penalty
    coefficients = np.linalg.solve(gram, matrix.T @ y)
    residual = y - matrix @ coefficients
    divisor = y.size
    objective = (np.sum(residual*residual) + penalty*np.sum(coefficients[1:]**2))/divisor
    gradient = []
    offset = 1
    for orders, (df, dd) in zip(spec.orders, derivatives):
        width = 2*len(orders)
        block = matrix[:, offset:offset+width].reshape(len(t), len(orders), 2)
        beta = coefficients[offset:offset+width].reshape(len(orders), 2, y.shape[1])
        slope = -block[:, :, 1, None]*beta[None, :, 0, :] + block[:, :, 0, None]*beta[None, :, 1, :]
        for derivative in (df, dd):
            dy = np.sum(slope*derivative[:, :, None], axis=1)
            gradient.append(float(-2*np.sum(residual*dy)/divisor))
        offset += width
    return float(objective), coefficients, residual, np.asarray(gradient)


def scale_training(y: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    # Normalize before variance calculation, so changing physical units does not
    # trip an absolute floor or underflow the squared deviations. Truly constant
    # training channels have no oscillatory evidence and receive zero residuals.
    amplitude = np.max(np.abs(y), axis=0)
    units = np.where(amplitude > 0, amplitude, 1.0)
    scaled = y/units
    center = scaled.mean(axis=0)
    deviation = (scaled-center).std(axis=0)
    active = deviation > 0
    mean = center*units
    scale = np.where(active, deviation*units, 1.0)
    normalized = np.divide(scaled-center, deviation,
                           out=np.zeros_like(scaled), where=active)
    return normalized, mean, scale


def spectral_candidates(t: FloatArray, y: FloatArray, config: ModelConfig
                        ) -> tuple[FloatArray, FloatArray, FloatArray]:
    dt = float(np.median(np.diff(t)))
    nfft = 1 << (8*len(t)-1).bit_length()
    spectrum = np.fft.rfft((y-y.mean(axis=0))*np.hanning(len(t))[:, None], n=nfft, axis=0)
    power = np.mean(np.abs(spectrum)**2, axis=1)
    frequencies = np.fft.rfftfreq(nfft, dt)
    resolution = 1.0/(t[-1]-t[0]+dt)
    peaks, _ = find_peaks(power, distance=max(1, round(.6*resolution/(frequencies[1]-frequencies[0]))))
    peaks = peaks[(frequencies[peaks] >= config.base_bounds[0]) &
                  (frequencies[peaks] <= config.maximum_frequency)]
    selected = sorted(peaks, key=lambda i: float(power[i]), reverse=True)[:config.spectral_peaks]
    return frequencies[np.asarray(selected, dtype=int)], frequencies, power


def bounds_for(spec: WaveSpec, extent: float, config: ModelConfig
               ) -> tuple[tuple[float, float], ...]:
    if config.relative_chirp_bound*extent >= 1:
        raise ValueError("Declared chirp range permits nonpositive instantaneous rate")
    growth = 1 + config.relative_chirp_bound*extent
    bounds: list[tuple[float, float]] = []
    for orders in spec.orders:
        root = config.source_bounds if spec.family in ("pulse", "two_phase") else config.base_bounds
        lower = root[0]
        upper = min(root[1], config.maximum_frequency/(max(orders)*growth))
        if spec.ratio is not None:
            # Source bounds refer to rates at the fitted time origin, for both
            # shared and separate families. The physical bandlimit additionally
            # constrains instantaneous modeled harmonics over the whole window.
            lower = max(lower, config.source_bounds[0]/min(spec.ratio))
            upper = min(upper, config.source_bounds[1]/max(spec.ratio))
        if upper <= lower:
            raise ValueError("Empty rate bounds after temporal bandlimit")
        bounds.extend(((lower, upper), (-config.relative_chirp_bound, config.relative_chirp_bound)))
    return tuple(bounds)


def distinct_seeds(values: list[float], lower: float, upper: float,
                   separation: float) -> list[float]:
    result: list[float] = []
    for value in values:
        if lower <= value <= upper and all(abs(value-v) >= separation for v in result):
            result.append(float(value))
    return result


def one_phase_seeds(spec: WaveSpec, peaks: FloatArray, frequencies: FloatArray,
                    power: FloatArray, bounds: tuple[tuple[float, float], ...],
                    duration: float, config: ModelConfig) -> list[FloatArray]:
    orders = np.asarray(spec.orders[0], dtype=float)
    lower, upper = bounds[0]
    proposals = [float(p/h) for p in peaks for h in orders]
    proposals.extend(np.linspace(lower, upper, 33).tolist())
    candidates = distinct_seeds(proposals, lower, upper, .08/duration/max(orders))
    def score(f: float) -> float:
        return float(np.sum(np.interp(f*orders, frequencies, power)))
    ordered = sorted(candidates, key=score, reverse=True)
    chosen = distinct_seeds(ordered, lower, upper, .45/duration/max(orders))[:config.seed_budget]
    return [np.array([f, 0.0]) for f in chosen]


def refine(t: FloatArray, y: FloatArray, spec: WaveSpec, seeds: list[FloatArray],
           bounds: tuple[tuple[float, float], ...], config: ModelConfig
           ) -> list[tuple[FloatArray, float, bool]]:
    ranked = sorted(seeds, key=lambda x: profile(t, y, spec, x, config)[0])
    results: list[tuple[FloatArray, float, bool]] = []
    for seed in ranked[:config.refine_budget]:
        # Frequency neighborhoods retain discrete aliases instead of making a
        # local optimizer responsible for a global nonlinear search.
        local = list(bounds)
        for j, orders in enumerate(spec.orders):
            radius = 1.5/(t[-1]-t[0])/max(orders)
            local[2*j] = (max(bounds[2*j][0], seed[2*j]-radius),
                          min(bounds[2*j][1], seed[2*j]+radius))
        def fun(x: FloatArray) -> tuple[float, FloatArray]:
            loss, _, _, gradient = profile(t, y, spec, x, config)
            return loss, gradient
        fit = minimize(fun, seed, method="L-BFGS-B", jac=True, bounds=local,
                       options={"maxiter": config.optimizer_iterations, "ftol": 1e-11,
                                "gtol": 1e-7, "maxls": 25})
        seed_loss = profile(t, y, spec, seed, config)[0]
        if float(fit.fun) <= seed_loss:
            results.append((np.asarray(fit.x), float(fit.fun), bool(fit.success)))
        else:
            results.append((seed.copy(), seed_loss, False))
    return results


def recenter(parameters: FloatArray, elapsed: float) -> FloatArray:
    result = parameters.copy()
    for j in range(len(parameters)//2):
        f, d = parameters[2*j:2*j+2]
        new_f = f*(1+d*elapsed)
        result[2*j:2*j+2] = (new_f, f*d/new_f)
    return result


def fit_families(times: FloatArray, observations: FloatArray, config: ModelConfig
                 ) -> dict[Family, WaveFit]:
    dt = validate_observations(times, observations)
    if config.maximum_frequency >= .5/dt:
        raise ValueError("Modeled temporal bandwidth must be below Nyquist")
    effective_horizon = hop_count(config.horizon_seconds, dt)*dt
    split = len(times)-hop_count(config.validation_seconds, dt)
    if split < 32:
        raise ValueError("Training prefix too short for inner validation")
    inner_t, inner_y = times[:split], observations[:split]
    validation_t, validation_y = times[split:], observations[split:]
    centered = inner_t - float((inner_t[0]+inner_t[-1])/2)
    center = float((inner_t[0]+inner_t[-1])/2)
    y, mean, scale = scale_training(inner_y)
    extent = max(abs(centered[0]), times[-1]+effective_horizon-center)
    peaks, frequencies, power = spectral_candidates(centered, y, config)
    simple = tuple(range(1, config.harmonics+1))
    specs = [WaveSpec("pulse", (simple,))]
    specs.extend(WaveSpec("periodic", (tuple(range(1, h+1)),))
                 for h in config.template_harmonics)
    specs.extend(WaveSpec("shared_pair", (tuple(sorted(set(
        [p*h for h in simple]+[q*h for h in simple]))),), (p, q)) for p, q in RATIOS)
    candidates: dict[Family, list[WaveFit]] = {f: [] for f in FAMILIES}
    pulse_parameters: list[FloatArray] = []
    for spec in specs:
        bounds = bounds_for(spec, extent, config)
        seeds = one_phase_seeds(spec, peaks, frequencies, power, bounds,
                                inner_t[-1]-inner_t[0]+dt, config)
        for parameters, objective, success in refine(centered, y, spec, seeds, bounds, config):
            _, coefficients, _, _ = profile(centered, y, spec, parameters, config)
            fit = WaveFit(spec, parameters, coefficients, center, mean, scale,
                          objective, 0.0, 0, 0.0, success, [])
            fit.validation_loss = float(np.mean(((validation_y-fit.predict(validation_t))/scale)**2))
            candidates[spec.family].append(fit)
            if spec.family == "pulse":
                pulse_parameters.append(parameters)
    pair_spec = WaveSpec("two_phase", (simple, simple))
    pair_bounds = bounds_for(pair_spec, extent, config)
    rates = [float(p[0]) for p in pulse_parameters]
    rates += [float(p/h) for p in peaks for h in simple]
    rates = distinct_seeds(rates, *pair_bounds[0], .4/(inner_t[-1]-inner_t[0]))[:14]
    pair_seeds = [np.array([a, 0.0, b, 0.0]) for a, b in combinations(rates, 2)
                  if abs(a-b) > .75/(inner_t[-1]-inner_t[0])]
    # Every fitted shared candidate supplies a nested separate-trajectory seed.
    # It uses inner training only, never its subsequent validation score.
    for candidate in candidates["shared_pair"]:
        assert candidate.spec.ratio is not None
        f, d = candidate.parameters
        p, q = candidate.spec.ratio
        pair_seeds.append(np.array([p*f, d, q*f, d]))
    if not pair_seeds:
        a, b = np.linspace(*pair_bounds[0], 4)[1:3]
        pair_seeds = [np.array([a, 0.0, b, 0.0])]
    for parameters, objective, success in refine(centered, y, pair_spec, pair_seeds,
                                                 pair_bounds, config):
        _, coefficients, _, _ = profile(centered, y, pair_spec, parameters, config)
        fit = WaveFit(pair_spec, parameters, coefficients, center, mean, scale,
                      objective, 0.0, 0, 0.0, success, [])
        fit.validation_loss = float(np.mean(((validation_y-fit.predict(validation_t))/scale)**2))
        candidates["two_phase"].append(fit)
    full_y, full_mean, full_scale = scale_training(observations)
    full_center = float((times[0]+times[-1])/2)
    full_t = times-full_center
    full_extent = max(abs(full_t[0]), full_t[-1]+effective_horizon)
    winners: dict[Family, WaveFit] = {}
    for family in FAMILIES:
        ordered = sorted(candidates[family], key=lambda f: f.validation_loss)
        chosen = ordered[0]
        aliases = [{"ratio": fit.spec.ratio, "orders": fit.spec.orders,
                    "parameters": fit.parameters.tolist(), "validation_loss": fit.validation_loss,
                    "optimizer_success": fit.converged} for fit in ordered]
        bounds = bounds_for(chosen.spec, full_extent, config)
        initial = recenter(chosen.parameters, full_center-center)
        initial = np.clip(initial, [b[0] for b in bounds], [b[1] for b in bounds])
        parameters, objective, success = refine(full_t, full_y, chosen.spec, [initial], bounds, config)[0]
        _, coefficients, _, _ = profile(full_t, full_y, chosen.spec, parameters, config)
        matrix, _ = design(full_t, chosen.spec, parameters)
        singular = np.linalg.svd(matrix, compute_uv=False)
        rank = int(np.sum(singular > singular[0]*1e-10))
        condition = float(singular[0]/max(singular[-1], 1e-300))
        winners[family] = WaveFit(chosen.spec, parameters, coefficients, full_center,
                                  full_mean, full_scale, objective, chosen.validation_loss,
                                  rank, condition, success, aliases)
    return winners


def ar_forecast(y: FloatArray, horizon: int, order: int) -> FloatArray:
    """Ridge autoregression per channel; recursively forecasts without actuals."""
    z, mean, scale = scale_training(y)
    out = np.empty((horizon, y.shape[1]))
    for c in range(y.shape[1]):
        x = np.column_stack([np.ones(len(y)-order)]+[z[order-k-1:-k-1, c] for k in range(order)])
        gram = x.T@x
        gram[np.diag_indices_from(gram)] += .01*len(x)
        gram[0, 0] -= .01*len(x)
        beta = np.linalg.solve(gram, x.T@z[order:, c])
        history = z[-order:, c].tolist()
        for i in range(horizon):
            value = float(beta[0]+np.dot(beta[1:], history[-order:][::-1]))
            # Declared clipping avoids explosive extrapolation; trained scale only.
            value = float(np.clip(value, -8.0, 8.0))
            out[i, c] = value
            history.append(value)
    return mean+out*scale


def unique_family_ablation(fit: WaveFit, train_times: FloatArray, train_y: FloatArray,
                           future_times: FloatArray, config: ModelConfig
                           ) -> tuple[list[FloatArray], list[int]]:
    """Refit after removing a family; keep any overlapping basis in the other.

    Shared models have deduplicated columns, so explicitly retain shared terms.
    Two-phase models keep separate blocks: deleting one whole block leaves the
    other block's overlapping terms intact. Conditional rank, not midpoint rate
    separation, diagnoses the additional linear evidence.
    """
    spec = fit.spec
    if spec.family == "shared_pair":
        assert spec.ratio is not None
        a, b = (set(r*k for k in range(1, config.harmonics+1)) for r in spec.ratio)
        removed = [a-b, b-a]
        columns = [[1+2*i+j for i, h in enumerate(spec.orders[0]) if h in unique for j in (0, 1)]
                   for unique in removed]
    elif spec.family == "two_phase":
        columns = []
        offset = 1
        for h in spec.orders:
            columns.append(list(range(offset, offset+2*len(h))))
            offset += 2*len(h)
    else:
        return [], []
    matrix, _ = design(train_times-fit.center, spec, fit.parameters)
    future, _ = design(future_times-fit.center, spec, fit.parameters)
    normalized = (train_y-fit.mean)/fit.scale
    predictions = []
    conditional_ranks = []
    full_singular = np.linalg.svd(matrix, compute_uv=False)
    threshold = full_singular[0]*1e-10
    full_rank = int(np.sum(full_singular > threshold))
    for delete in columns:
        keep = [i for i in range(matrix.shape[1]) if i not in delete]
        x = matrix[:, keep]
        conditional_ranks.append(full_rank-int(np.sum(np.linalg.svd(x, compute_uv=False) > threshold)))
        gram = x.T@x
        penalty = config.ridge_per_sample*len(x)
        gram[np.diag_indices_from(gram)] += penalty
        gram[0, 0] -= penalty
        coefficients = np.linalg.solve(gram, x.T@normalized)
        predictions.append(fit.mean+(future[:, keep]@coefficients)*fit.scale)
    return predictions, conditional_ranks


def predictive_state(history: list[dict], current_fits: dict, config: ModelConfig) -> dict:
    """Declared, uncalibrated forecast-gain rule using only matured blocks.

    The result does not label a clock valid or infer causal coupling. Additional
    trajectories can win because of waveform/dynamics misspecification.
    """
    recent = history[-config.history_blocks:]
    if len(recent) < config.minimum_history_blocks:
        return {"outcome": "warming", "matured_blocks": len(recent)}
    names = ("mean", "ar", *FAMILIES)
    average = {name: float(np.mean([r["losses"][name] for r in recent])) for name in names}
    baseline = min(average["mean"], average["ar"])
    if baseline <= config.numerical_loss_floor:
        return {"outcome": "unresolved", "matured_blocks": len(recent),
                "reason": "baseline_error_at_numerical_floor", "baseline_mean_loss": baseline}
    single = min(("pulse", "periodic", "shared_pair"), key=lambda name: average[name])
    needed = int(np.ceil(config.consistent_fraction*len(recent)-1e-12))
    consistency = {name: sum(r["losses"][name] <= (1-config.baseline_gain)*
                            min(r["losses"]["mean"], r["losses"]["ar"]) for r in recent)
                   for name in (single, "two_phase")}
    cycle_ok = {name: min(current_fits[name]["observed_base_cycles"]) >= config.minimum_base_cycles
                for name in (single, "two_phase")}
    sufficient = {name: average[name] <= (1-config.baseline_gain)*baseline and
                         consistency[name] >= needed and cycle_ok[name]
                   for name in (single, "two_phase")}
    # Source labels are not tracked across fits. Take the weaker family's gain
    # within each block before aggregating, preserving independent label swaps.
    weaker_gains = [min(r["fits"]["two_phase"]["future_ablation_losses"])
                    - r["losses"]["two_phase"] for r in recent]
    mean_weaker_gain = float(np.mean(weaker_gains))
    both_supported_blocks = sum(gain >= max(config.numerical_loss_floor,
                               config.ablation_gain*min(r["losses"]["mean"], r["losses"]["ar"]))
                                for gain, r in zip(weaker_gains, recent))
    both_families = min(current_fits["two_phase"]["conditional_rank_per_family"]) > 0 and \
        mean_weaker_gain >= max(config.numerical_loss_floor, config.ablation_gain*baseline) and \
        both_supported_blocks >= needed
    additional = sufficient["two_phase"] and both_families and \
        average["two_phase"] <= (1-config.additional_phase_gain)*average[single]
    outcome = ("additional_phase_forecast_gain" if additional else
               "one_phase_forecast_gain" if sufficient[single] else "unresolved")
    return {"outcome": outcome, "matured_blocks": len(recent),
            "best_one_phase_family": single, "baseline_mean_loss": baseline,
            "one_phase_mean_loss": average[single], "two_phase_mean_loss": average["two_phase"],
            "consistent_blocks": consistency, "required_consistent_blocks": needed,
            "current_cycle_coverage": cycle_ok, "mean_weaker_family_ablation_gain": mean_weaker_gain,
            "blocks_with_both_families_supported": both_supported_blocks,
            "interpretation": "Uncalibrated predictive comparison, not causal clock validity"}


def replay(times: FloatArray, observations: FloatArray, config: ModelConfig = ModelConfig(),
           origins: list[int] | None = None) -> dict:
    dt = validate_observations(times, observations)
    train = hop_count(config.train_seconds, dt)
    horizon = hop_count(config.horizon_seconds, dt)
    stride = hop_count(config.stride_seconds, dt)
    if stride < horizon:
        raise ValueError("Forecast blocks must be disjoint before the next decision")
    if origins is None:
        origins = list(range(train-1, len(times)-horizon, stride))
    if any(b-a < horizon for a, b in zip(origins, origins[1:])):
        raise ValueError("Origins must increase with disjoint matured forecast blocks")
    names = ("mean", "ar", *FAMILIES)
    records = []
    past_losses: list[dict[str, float]] = []
    for origin in origins:
        if origin < train-1 or origin+horizon >= len(times):
            raise ValueError("Origin outside complete training/forecast support")
        train_t = times[origin-train+1:origin+1]
        train_y = observations[origin-train+1:origin+1]
        future_t = times[origin+1:origin+horizon+1]
        # Inference receives only the prefix. Truth/labels are not an argument.
        fits = fit_families(train_t, train_y, config)
        forecasts = {name: fit.predict(future_t) for name, fit in fits.items()}
        forecasts["mean"] = np.broadcast_to(train_y.mean(axis=0), (horizon, observations.shape[1]))
        forecasts["ar"] = ar_forecast(train_y, horizon, config.ar_order)
        details = {name: fit.record(train_t, future_t) for name, fit in fits.items()}
        ablations: dict[str, list[FloatArray]] = {}
        for name in ("shared_pair", "two_phase"):
            predictions, counts = unique_family_ablation(fits[name], train_t, train_y, future_t, config)
            details[name]["conditional_rank_per_family"] = counts
            ablations[name] = predictions
        history = past_losses[-config.history_blocks:]
        mature = len(history) >= config.minimum_history_blocks
        selected = min(names, key=lambda n: np.mean([x[n] for x in history])) if mature else "mean"
        evidence = predictive_state(records, details, config)
        # Future samples are accessed only after fits, forecasts, and choice exist.
        actual = observations[origin+1:origin+horizon+1]
        _, _, scale = scale_training(train_y)
        losses = {name: float(np.mean(((actual-prediction)/scale)**2))
                  for name, prediction in forecasts.items()}
        for name in ("shared_pair", "two_phase"):
            details[name]["future_ablation_losses"] = [float(np.mean(((actual-p)/scale)**2)) for p in ablations[name]]
        records.append({"origin": origin, "time_seconds": float(times[origin]),
                        "forecast_end_seconds": float(future_t[-1]),
                        "selection_used_matured_blocks": len(history), "selected": selected,
                        "predictive_evidence": evidence,
                        "selected_loss": losses[selected], "losses": losses, "fits": details,
                        "baseline_forecasts": {"mean": forecasts["mean"][0].tolist(), "ar": forecasts["ar"].tolist()},
                        "forecast_first": {n: forecasts[n][0].tolist() for n in names},
                        "forecast_last": {n: forecasts[n][-1].tolist() for n in names}})
        past_losses.append(losses)
    if not records:
        raise ValueError("No complete evaluation blocks")
    mature_records = records[config.minimum_history_blocks:]
    return {"schema": "mixed-rhythm-forecast/1", "config": asdict(config), "ratios": RATIOS,
            "interpretation": "Predictive representations, not causal coupling or source separation",
            "summary": {"origins": len(records),
                        "mean_normalized_mse": {n: float(np.mean([r["losses"][n] for r in records])) for n in names},
                        "selected_normalized_mse": float(np.mean([r["selected_loss"] for r in records])),
                        "mature_selected_normalized_mse": (float(np.mean([r["selected_loss"] for r in mature_records]))
                                                            if mature_records else None),
                        "selections": {n: sum(r["selected"] == n for r in records) for n in names}},
            "records": records}
