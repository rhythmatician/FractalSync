"""Offline factorial rhythm forecasts with nonlinear phase and variable waveforms.

This is an experimental predictor, outside the runtime/training import graph.
Shared/independent are representations, not identified physical clock causes.
Affine Fourier coefficients can absorb small phase drift; no probability or
clock-validity interpretation follows from the descriptive evidence rules.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from mixed_rhythm_models import (
    ModelConfig as PreviousConfig, ar_forecast, hop_count, scale_training,
    spectral_candidates, validate_observations,
)

FloatArray = NDArray[np.float64]
Kind = Literal["shared", "separate", "periodic"]
TAU = 2.0 * np.pi
RATIOS = tuple((p, q) for q in range(2, 14) for p in range(1, q)
               if math.gcd(p, q) == 1)
FAMILIES = tuple(f"{kind}_{degree}_{wave}" for kind in ("shared", "separate")
                 for degree in (2, 3) for wave in (0, 1)) + ("periodic_3_0",)


@dataclass(frozen=True)
class Config:
    train_seconds: float = 12.0
    validation_seconds: float = 3.0
    horizon_seconds: float = 1.0
    stride_seconds: float = 2.0
    harmonics: int = 4
    template_harmonics: tuple[int, ...] = (16, 36, 52)
    source_bounds: tuple[float, float] = (0.5, 6.0)
    base_bounds: tuple[float, float] = (0.125, 2.0)
    maximum_frequency: float = 20.0
    ridge_per_sample: float = 0.001
    slope_ridge_multiplier: float = 4.0
    spectral_peaks: int = 14
    proposals_per_ratio: int = 5
    screening_relative_slopes: tuple[float, ...] = (-0.04, -0.02, 0.0, 0.02, 0.04)
    shared_seed_budget: int = 5
    separate_seed_budget: int = 6
    periodic_seed_budget: int = 2
    optimizer_iterations: int = 90
    complexity_weights: tuple[float, ...] = (0.0, 0.25, 1.0, 4.0)
    primary_complexity_weight: float = 1.0
    history_blocks: int = 6
    minimum_history_blocks: int = 3
    ar_order: int = 12
    baseline_gain: float = 0.20
    additional_phase_gain: float = 0.10
    ablation_gain: float = 0.05
    consistent_fraction: float = 2.0 / 3.0
    minimum_base_cycles: float = 3.0
    numerical_loss_floor: float = 1e-12


@dataclass(frozen=True)
class Frame:
    start: float
    span: float
    wave_center: float
    wave_scale: float


@dataclass(frozen=True)
class Spec:
    kind: Kind
    phase_degree: int
    wave_degree: int
    orders: tuple[tuple[int, ...], ...]
    ratio: tuple[int, int] | None = None

    @property
    def family(self) -> str:
        return f"{self.kind}_{self.phase_degree}_{self.wave_degree}"

    @property
    def phase_count(self) -> int:
        return len(self.orders) if self.kind == "separate" else 1


def phase_basis(times: FloatArray, degree: int, frame: Frame) -> FloatArray:
    """Integral of Bernstein rate controls, zero phase at frame.start.

    Degree 2 phase integrates a degree 1 rate; degree 3 integrates degree 2.
    The frame covers the available training interval and requested future times.
    It depends on timestamps only and is identical for inner fitting and refit.
    """
    u = (times - frame.start) / frame.span
    if degree == 2:
        return frame.span * np.column_stack((u - u*u/2, u*u/2))
    if degree == 3:
        return frame.span * np.column_stack((u-u*u+u**3/3, u*u-2*u**3/3, u**3/3))
    raise ValueError("Phase degree must be 2 or 3")


def rate_basis(times: FloatArray, degree: int, frame: Frame) -> FloatArray:
    u = (times - frame.start) / frame.span
    if degree == 2:
        return np.column_stack((1-u, u))
    if degree == 3:
        return np.column_stack(((1-u)**2, 2*u*(1-u), u*u))
    raise ValueError("Phase degree must be 2 or 3")


def elevate(parameters: FloatArray, phase_count: int) -> FloatArray:
    """Exact degree elevation from linear to quadratic Bernstein rates."""
    out = []
    for group in range(phase_count):
        a, b = parameters[2*group:2*group+2]
        out.extend((a, (a+b)/2, b))
    return np.asarray(out, dtype=np.float64)


def rate_extrema(controls: FloatArray, degree: int, frame: Frame,
                 first: float, last: float) -> tuple[float, float]:
    """Actual continuous extrema, including a quadratic rate's interior vertex."""
    points = [first, last]
    if degree == 3:
        a, b, c = controls
        curvature = a - 2*b + c
        if curvature != 0:
            u = (a-b)/curvature
            time = frame.start + frame.span*u
            if first < time < last:
                points.append(float(time))
    rates = rate_basis(np.asarray(points), degree, frame) @ controls
    return float(np.min(rates)), float(np.max(rates))


def design(times: FloatArray, spec: Spec, parameters: FloatArray, frame: Frame,
           derivatives: bool = True) -> tuple[FloatArray, list[FloatArray]]:
    if spec.wave_degree not in (0, 1) or len(parameters) != spec.phase_count*spec.phase_degree:
        raise ValueError("Invalid waveform degree or phase parameter count")
    phase = phase_basis(times, spec.phase_degree, frame)
    x = (times-frame.wave_center)/frame.wave_scale
    columns = [np.ones(len(times))]
    if spec.wave_degree:
        columns.append(x)
    blocks = []
    for group, orders in enumerate(spec.orders):
        owner = group if spec.kind == "separate" else 0
        controls = parameters[owner*spec.phase_degree:(owner+1)*spec.phase_degree]
        h = np.asarray(orders, dtype=np.float64)
        angles = TAU*(phase@controls)[:, None]*h[None, :]
        trig = np.stack((np.cos(angles), np.sin(angles)), axis=2).reshape(len(times), -1)
        start = len(columns)
        columns.extend(trig.T)
        if spec.wave_degree:
            columns.extend((x[:, None]*trig).T)
        blocks.append((owner, h, trig, start))
    matrix = np.column_stack(columns)
    gradients = [np.zeros_like(matrix) for _ in parameters] if derivatives else []
    if derivatives:
        for owner, h, trig, start in blocks:
            pairs = trig.reshape(len(times), len(h), 2)
            rotation = np.stack((-pairs[:, :, 1], pairs[:, :, 0]), axis=2)
            width = trig.shape[1]
            for j in range(spec.phase_degree):
                deriv = (rotation*(TAU*phase[:, j, None, None]*h[None, :, None])).reshape(len(times), width)
                gradients[owner*spec.phase_degree+j][:, start:start+width] = deriv
                if spec.wave_degree:
                    gradients[owner*spec.phase_degree+j][:, start+width:start+2*width] = x[:, None]*deriv
    return matrix, gradients


def penalty_weights(spec: Spec, config: Config) -> FloatArray:
    weights = [0.0]
    if spec.wave_degree:
        weights.append(config.slope_ridge_multiplier)
    for orders in spec.orders:
        weights.extend([1.0]*(2*len(orders)))
        if spec.wave_degree:
            weights.extend([config.slope_ridge_multiplier]*(2*len(orders)))
    return np.asarray(weights, dtype=np.float64)


def profile(times: FloatArray, y: FloatArray, spec: Spec, parameters: FloatArray,
            frame: Frame, config: Config, gradient: bool = True
            ) -> tuple[float, FloatArray, FloatArray, FloatArray]:
    matrix, derivatives = design(times, spec, parameters, frame, gradient)
    penalty = config.ridge_per_sample*len(times)*penalty_weights(spec, config)
    gram = matrix.T@matrix
    gram[np.diag_indices_from(gram)] += penalty
    coefficients = np.linalg.solve(gram, matrix.T@y)
    residual = y-matrix@coefficients
    objective = (np.sum(residual**2)+np.sum(penalty[:, None]*coefficients**2))/y.size
    grad = np.asarray([-2*np.sum(residual*(d@coefficients))/y.size for d in derivatives])
    return float(objective), coefficients, residual, grad


def effective_df(matrix: FloatArray, spec: Spec, config: Config) -> float:
    raw = matrix.T@matrix
    gram = raw.copy()
    gram[np.diag_indices_from(gram)] += config.ridge_per_sample*len(matrix)*penalty_weights(spec, config)
    return float(np.trace(np.linalg.solve(gram, raw)))


def gamma_bits(n: int) -> int:
    if n < 1:
        raise ValueError("Elias gamma code requires a positive integer")
    return 2*(n.bit_length()-1)+1


def canonical_ratio(p: int, q: int) -> tuple[int, int]:
    if p <= 0 or q <= 0:
        raise ValueError("Positive integer orders required")
    divisor = math.gcd(p, q)
    return tuple(sorted((p//divisor, q//divisor)))


def structural_bits(spec: Spec) -> int:
    # One model/baseline bit, two kind bits, phase and waveform bits, then
    # gamma-coded harmonic count. A shared form also declares two integers.
    h = len(spec.orders[0])
    cost = 5+gamma_bits(h)
    if spec.kind == "shared":
        assert spec.ratio is not None
        p, q = canonical_ratio(*spec.ratio)
        cost += gamma_bits(p)+gamma_bits(q)
    return cost


def complexity_components(matrix: FloatArray, spec: Spec, channels: int,
                           config: Config) -> dict:
    df = effective_df(matrix, spec, config)
    nonlinear = spec.phase_count*spec.phase_degree
    bits = structural_bits(spec)
    units = 2*channels*df+nonlinear*math.log(len(matrix))+2*math.log(2)*bits
    return {"linear_effective_df_per_channel": df,
            "nonlinear_parameter_count": nonlinear, "structural_bits": bits,
            "normalized_complexity": units/(len(matrix)*channels),
            "inner_sample_count": len(matrix), "channel_count": channels,
            "interpretation": "Declared structural preference; not calibrated likelihood, BIC, or posterior"}


def bounds_for(spec: Spec, config: Config) -> tuple[tuple[float, float], ...]:
    bounds = []
    for owner in range(spec.phase_count):
        groups = [spec.orders[owner]] if spec.kind == "separate" else spec.orders
        top = max(max(group) for group in groups)
        lower, upper = config.source_bounds if spec.kind == "separate" else config.base_bounds
        upper = min(upper, config.maximum_frequency/top)
        if spec.kind == "shared":
            assert spec.ratio is not None
            lower = max(lower, config.source_bounds[0]/min(spec.ratio))
            upper = min(upper, config.source_bounds[1]/max(spec.ratio))
        if upper <= lower:
            raise ValueError("Empty Bernstein control-rate interval")
        bounds.extend([(lower, upper)]*spec.phase_degree)
    return tuple(bounds)


@dataclass
class Fit:
    spec: Spec
    parameters: FloatArray
    coefficients: FloatArray
    frame: Frame
    mean: FloatArray
    scale: FloatArray
    objective: float
    validation_loss: float
    complexity: dict
    converged: bool
    seed_retained: bool = False
    aliases: list[dict] | None = None

    def predict(self, times: FloatArray) -> FloatArray:
        matrix, _ = design(times, self.spec, self.parameters, self.frame, False)
        return self.mean+(matrix@self.coefficients)*self.scale

    def record(self, training_times: FloatArray, future_times: FloatArray,
               config: Config = Config()) -> dict:
        matrix, _ = design(training_times, self.spec, self.parameters, self.frame, False)
        singular = np.linalg.svd(matrix, compute_uv=False)
        rank = int(np.sum(singular > singular[0]*1e-10))
        intervals, cycles = [], []
        for owner in range(self.spec.phase_count):
            controls = self.parameters[owner*self.spec.phase_degree:(owner+1)*self.spec.phase_degree]
            intervals.append(rate_extrema(controls, self.spec.phase_degree, self.frame,
                                         float(training_times[0]), float(future_times[-1])))
            basis = phase_basis(training_times[[0, -1]], self.spec.phase_degree, self.frame)
            cycles.append(float((basis[1]-basis[0])@controls))
        maximum = max(intervals[g if self.spec.kind == "separate" else 0][1]*max(orders)
                      for g, orders in enumerate(self.spec.orders))
        return {"spec": asdict(self.spec), "family": self.spec.family,
                "parameters": self.parameters.tolist(), "coefficients": self.coefficients.tolist(),
                "frame": asdict(self.frame), "training_mean": self.mean.tolist(),
                "training_scale": self.scale.tolist(), "training_objective": self.objective,
                "validation_loss": self.validation_loss, "complexity": self.complexity,
                "full_complexity": complexity_components(matrix, self.spec, len(self.mean), config),
                "rank": rank, "columns": matrix.shape[1],
                "condition_number": float(singular[0]/max(singular[-1], 1e-300)),
                "optimizer_success": self.converged, "seed_retained": self.seed_retained,
                "continuous_rate_intervals": intervals, "observed_base_cycles": cycles,
                "maximum_modeled_frequency": maximum,
                "competing_validation_aliases": self.aliases or []}


def weight_key(weight: float) -> str:
    return format(weight, ".17g")


def _spec(kind: Kind, degree: int, wave: int, config: Config,
          ratio: tuple[int, int] | None = None, harmonics: int | None = None) -> Spec:
    h = tuple(range(1, (harmonics or config.harmonics)+1))
    if kind == "shared":
        assert ratio is not None
        orders = tuple(tuple(r*k for k in h) for r in ratio)
    elif kind == "separate":
        orders = (h, h)
    else:
        orders = (h,)
    return Spec(kind, degree, wave, orders, ratio)


def _rate_proposals(spec: Spec, peaks: FloatArray, frequencies: FloatArray,
                    power: FloatArray, duration: float, config: Config,
                    budget: int, fundamentals_only: bool = False) -> list[float]:
    lower, upper = bounds_for(spec, config)[0]
    orders = sorted(set(k for group in spec.orders for k in group))
    proposals = [float(f/h) for f in peaks for h in orders]
    proposals.extend(np.linspace(lower, upper, 37).tolist())
    def spectral_score(f: float) -> float:
        # A screening statistic only. Actual profile loss ranks retained seeds.
        return sum(float(np.sum(np.interp(f*np.asarray(group[:1] if fundamentals_only else group), frequencies, power)))
                   for group in spec.orders)
    ordered = sorted(set(f for f in proposals if lower <= f <= upper),
                     key=lambda f: (-spectral_score(f), f))
    selected: list[float] = []
    separation = .4/duration/max(orders)
    for f in ordered:
        if all(abs(f-existing) >= separation for existing in selected):
            selected.append(f)
        if len(selected) == budget:
            break
    return selected


def project_cubic_to_quadratic(times: FloatArray, controls: FloatArray, frame: Frame) -> FloatArray:
    """Inner-prefix phase projection; the fitted constant is a waveform gauge.

    This supplies an initialization only. The quadratic model then optimizes
    its own objective. Rate bounds are applied by the usual bounded refiner.
    """
    x = np.column_stack((np.ones(len(times)), phase_basis(times, 2, frame)))
    target = phase_basis(times, 3, frame)@controls
    coefficients, _, _, _ = np.linalg.lstsq(x, target, rcond=None)
    return coefficients[1:]


def _refine_one(times: FloatArray, y: FloatArray, spec: Spec, seed: FloatArray,
                frame: Frame, config: Config) -> tuple[FloatArray, float, bool, bool]:
    bounds = bounds_for(spec, config)
    initial = np.clip(seed, [x[0] for x in bounds], [x[1] for x in bounds])
    seed_loss = profile(times, y, spec, initial, frame, config, False)[0]
    def objective(parameters: FloatArray) -> tuple[float, FloatArray]:
        value, _, _, gradient = profile(times, y, spec, parameters, frame, config)
        return value, gradient
    result = minimize(objective, initial, method="L-BFGS-B", jac=True, bounds=bounds,
                      options={"maxiter": config.optimizer_iterations, "ftol": 1e-10,
                               "gtol": 1e-7, "maxls": 30})
    if np.isfinite(result.fun) and float(result.fun) <= seed_loss and np.isfinite(result.x).all():
        return np.asarray(result.x), float(result.fun), bool(result.success), False
    return initial, seed_loss, False, True


def _rank_seeds(times: FloatArray, y: FloatArray, spec: Spec,
                seeds: list[FloatArray], frame: Frame, config: Config,
                budget: int) -> list[FloatArray]:
    bounds = bounds_for(spec, config)
    unique: dict[tuple[float, ...], FloatArray] = {}
    for seed in seeds:
        x = np.clip(seed, [b[0] for b in bounds], [b[1] for b in bounds])
        if spec.kind == "separate":
            blocks = sorted(x.reshape(spec.phase_count, spec.phase_degree),
                            key=lambda v: (float(np.mean(v)), tuple(float(z) for z in v)))
            x = np.concatenate(blocks)
        unique.setdefault(tuple(np.round(x, 12)), x)
    ranked = sorted(unique.values(), key=lambda p: (
        profile(times, y, spec, p, frame, config, False)[0], tuple(float(x) for x in p)))
    return ranked[:budget]


def _nested_parameters(shared: Fit) -> FloatArray:
    assert shared.spec.ratio is not None
    return np.concatenate([r*shared.parameters for r in shared.spec.ratio])


def fit_families(times: FloatArray, observations: FloatArray,
                 config: Config = Config()) -> tuple[dict[str, Fit], dict[str, dict[str, str]], dict]:
    """Return unique refits and each fixed complexity policy's family choices.

    All spectral proposals and nonlinear seeds use the inner prefix only.
    Validation determines the discrete winner; a winner is then refitted on the
    full available history. No current future values are supplied to this API.
    """
    dt = validate_observations(times, observations)
    if config.maximum_frequency >= .5/dt or config.maximum_frequency <= 0:
        raise ValueError("Temporal bandwidth must be positive and below Nyquist")
    if config.primary_complexity_weight not in config.complexity_weights:
        raise ValueError("Primary complexity weight must be in the frozen menu")
    if config.ridge_per_sample <= 0 or config.slope_ridge_multiplier <= 0:
        raise ValueError("Positive declared ridge weights required")
    if len(set(config.complexity_weights)) != len(config.complexity_weights) or any(
            not math.isfinite(w) or w < 0 for w in config.complexity_weights):
        raise ValueError("Complexity weights must be distinct finite nonnegative values")
    horizon = hop_count(config.horizon_seconds, dt)
    split = len(times)-hop_count(config.validation_seconds, dt)
    if split < 32:
        raise ValueError("Inner training prefix is too short")
    frame = Frame(float(times[0]), float(times[-1]+horizon*dt-times[0]),
                  float((times[0]+times[-1])/2), float((times[-1]-times[0])/2))
    inner_t, validation_t = times[:split], times[split:]
    y, mean, scale = scale_training(observations[:split])
    spectral_config = PreviousConfig(base_bounds=config.base_bounds,
                                    maximum_frequency=config.maximum_frequency,
                                    spectral_peaks=config.spectral_peaks)
    peaks, frequencies, power = spectral_candidates(inner_t-inner_t[0], y, spectral_config)
    duration = float(inner_t[-1]-inner_t[0]+dt)
    candidates: dict[str, list[Fit]] = {name: [] for name in FAMILIES}

    def fit_candidate(spec: Spec, seed: FloatArray) -> Fit:
        parameters, objective, success, retained = _refine_one(inner_t, y, spec, seed, frame, config)
        _, coefficients, _, _ = profile(inner_t, y, spec, parameters, frame, config, False)
        matrix, _ = design(inner_t, spec, parameters, frame, False)
        complexity = complexity_components(matrix, spec, y.shape[1], config)
        fit = Fit(spec, parameters, coefficients, frame, mean, scale, objective,
                  0.0, complexity, success, retained)
        fit.validation_loss = float(np.mean(((observations[split:]-fit.predict(validation_t))/scale)**2))
        candidates[spec.family].append(fit)
        return fit

    # Independent cubic proposals prevent quadratic misspecification from
    # deciding which aliases a higher-order family is allowed to consider.
    # Every ratio has its protected Q path plus two data-only spectral paths.
    # Pool keys retain ratio AND trajectory, never just the integer ratio.
    skipped_ratios = []
    prefit_records = []
    pool: list[dict] = []
    inner_center = float((inner_t[0]+inner_t[-1])/2)
    for ratio in RATIOS:
        qspec = _spec("shared", 2, 0, config, ratio)
        cspec = _spec("shared", 3, 0, config, ratio)
        try:
            rates = _rate_proposals(qspec, peaks, frequencies, power, duration,
                                    config, config.proposals_per_ratio)
        except ValueError:
            skipped_ratios.append(ratio)
            continue
        endpoints = np.asarray([frame.start, frame.start+frame.span])-inner_center
        def slope_seeds(rate: float) -> list[FloatArray]:
            return [rate*(1+slope*endpoints) for slope in config.screening_relative_slopes]
        seeds = [seed for rate in rates for seed in slope_seeds(rate)]
        chosen = _rank_seeds(inner_t, y, qspec, seeds, frame, config, 1)[0]
        qp, qo, qs, qr = _refine_one(inner_t, y, qspec, chosen, frame, config)
        entries = [{"ratio": ratio, "lineage": "protected_quadratic",
                    "initial_frequency": float(np.mean(chosen)),
                    "quadratic_parameters": qp, "cubic_parameters": elevate(qp, 1),
                    "prefit_objective": qo, "optimizer_success": qs, "seed_retained": qr}]
        fundamentals = _rate_proposals(qspec, peaks, frequencies, power, duration,
                                         config, config.proposals_per_ratio, True)
        cubic_rates = [("harmonic_comb", rates[0])]
        separation = .75/duration/min(ratio)
        distinct_fundamentals = [f for f in fundamentals if abs(f-rates[0]) >= separation]
        if distinct_fundamentals:
            cubic_rates.append(("fundamental_comb", distinct_fundamentals[0]))
        else:
            lower, upper = bounds_for(qspec, config)[0]
            mates = [f for f in (rates[0]/2, rates[0]*2) if lower <= f <= upper]
            if mates:
                def mate_score(f: float) -> float:
                    return sum(float(np.sum(np.interp(f*np.asarray(group), frequencies, power)))
                               for group in qspec.orders)
                cubic_rates.append(("admissible_harmonic_mate", max(mates, key=mate_score)))
            else:
                alternatives = [f for f in rates[1:] if abs(f-rates[0]) >= separation]
                if alternatives:
                    cubic_rates.append(("distinct_harmonic_comb", alternatives[0]))
        for lineage, rate in cubic_rates:
            seeds3 = [elevate(seed, 1) for seed in slope_seeds(rate)]
            chosen3 = _rank_seeds(inner_t, y, cspec, seeds3, frame, config, 1)[0]
            cp, co, success, retained = _refine_one(inner_t, y, cspec, chosen3, frame, config)
            entries.append({"ratio": ratio, "lineage": "direct_cubic_"+lineage,
                            "initial_frequency": rate,
                            "quadratic_parameters": project_cubic_to_quadratic(inner_t, cp, frame),
                            "cubic_parameters": cp, "prefit_objective": co,
                            "optimizer_success": success, "seed_retained": retained})
        for entry in entries:
            scores = {}
            for degree, wave in ((2, 0), (2, 1), (3, 0), (3, 1)):
                spec = _spec("shared", degree, wave, config, ratio)
                parameters = entry["quadratic_parameters"] if degree == 2 else entry["cubic_parameters"]
                bounds = bounds_for(spec, config)
                parameters = np.clip(parameters, [b[0] for b in bounds], [b[1] for b in bounds])
                scores[spec.family] = profile(inner_t, y, spec, parameters, frame, config, False)[0]
            entry["crossed_inner_profile_scores"] = scores
            entry["pool_index"] = len(pool)
            pool.append(entry)
            prefit_records.append({**entry,
                                   "quadratic_parameters": entry["quadratic_parameters"].tolist(),
                                   "cubic_parameters": entry["cubic_parameters"].tolist()})
    retained_indices: set[int] = set()
    for family in ("shared_2_0", "shared_2_1", "shared_3_0", "shared_3_1"):
        ranked = sorted(range(len(pool)), key=lambda i: (pool[i]["crossed_inner_profile_scores"][family], i))
        retained_indices.update(ranked[:config.shared_seed_budget])
    retained_pool = [pool[i] for i in sorted(retained_indices)]
    if not retained_pool:
        raise ValueError("No admissible shared-ratio candidates")
    retained_ratios = list(dict.fromkeys(entry["ratio"] for entry in retained_pool))
    for degree, wave in ((2, 0), (3, 0), (2, 1), (3, 1)):
        for entry in retained_pool:
            ratio = entry["ratio"]
            spec = _spec("shared", degree, wave, config, ratio)
            seed = entry["quadratic_parameters"] if degree == 2 else entry["cubic_parameters"]
            fit_candidate(spec, seed)

    separate_spec = _spec("separate", 2, 0, config)
    lower, upper = bounds_for(separate_spec, config)[0]
    rates = sorted(set(float(p/h) for p in peaks for h in range(1, config.harmonics+1)
                       if lower <= p/h <= upper),
                   key=lambda f: (-float(np.interp(f, frequencies, power)), f))[:12]
    seeds = [np.asarray([a, a, b, b]) for a, b in combinations(rates, 2)
             if abs(a-b) > .5/duration]
    seeds.extend(_nested_parameters(fit) for fit in candidates["shared_2_0"])
    for seed in _rank_seeds(inner_t, y, separate_spec, seeds, frame, config, config.separate_seed_budget):
        fit_candidate(separate_spec, seed)
    for degree, wave in ((3, 0), (2, 1), (3, 1)):
        spec = _spec("separate", degree, wave, config)
        seeds = [_nested_parameters(fit) for fit in candidates[f"shared_{degree}_{wave}"]]
        previous_names = (("separate_2_0",) if (degree, wave) != (3, 1)
                          else ("separate_3_0", "separate_2_1"))
        for name in previous_names:
            for previous in candidates[name]:
                seeds.append(elevate(previous.parameters, 2)
                             if degree == 3 and previous.spec.phase_degree == 2
                             else previous.parameters)
        for seed in _rank_seeds(inner_t, y, spec, seeds, frame, config, config.separate_seed_budget):
            fit_candidate(spec, seed)

    for h in config.template_harmonics:
        spec = _spec("periodic", 3, 0, config, harmonics=h)
        rates = _rate_proposals(spec, peaks, frequencies, power, duration,
                                config, config.periodic_seed_budget)
        seeds = []
        for rate in rates:
            endpoints = np.asarray([frame.start, frame.start+frame.span])-inner_center
            seeds.extend(elevate(rate*(1+slope*endpoints), 1)
                         for slope in config.screening_relative_slopes)
        # Shared candidates supply data-only dense-template seeds, including
        # lower base-rate aliases. This does not make the bandwidth-restricted
        # and differently penalized model classes strictly nested.
        lower, upper = bounds_for(spec, config)[0]
        for shared in candidates["shared_3_0"]:
            for divisor in (1, 2, 3, 4):
                seed = shared.parameters/divisor
                if np.min(seed) >= lower and np.max(seed) <= upper:
                    seeds.append(seed)
        for seed in _rank_seeds(inner_t, y, spec, seeds, frame, config, config.periodic_seed_budget):
            fit_candidate(spec, seed)

    # Refit each distinct validation winner once, even when several fixed
    # complexity policies agree. Sensitivity does not rerun or tune the search.
    full_y, full_mean, full_scale = scale_training(observations)
    refits: dict[str, Fit] = {}
    policies: dict[str, dict[str, str]] = {}
    for weight in config.complexity_weights:
        policy: dict[str, str] = {}
        for family in FAMILIES:
            options = candidates[family]
            ordered = sorted(range(len(options)), key=lambda i: (
                options[i].validation_loss+weight*options[i].complexity["normalized_complexity"], i))
            winner_index = ordered[0]
            chosen = options[winner_index]
            key = f"{family}:candidate{winner_index}"
            policy[family] = key
            if key in refits:
                continue
            parameters, objective, success, retained = _refine_one(
                times, full_y, chosen.spec, chosen.parameters, frame, config)
            _, coefficients, _, _ = profile(times, full_y, chosen.spec, parameters, frame, config, False)
            aliases = [{"candidate_index": i, "spec": asdict(option.spec),
                        "parameters": option.parameters.tolist(),
                        "validation_loss": option.validation_loss,
                        "complexity": option.complexity,
                        "optimizer_success": option.converged,
                        "seed_retained": option.seed_retained}
                       for i, option in enumerate(options)]
            refits[key] = Fit(chosen.spec, parameters, coefficients, frame, full_mean, full_scale,
                              objective, chosen.validation_loss, chosen.complexity,
                              success, retained, aliases)
        policies[weight_key(weight)] = policy
    search = {"admissible_prefitted_ratios": len(RATIOS)-len(skipped_ratios),
              "shared_pool_quota_per_crossed_objective": config.shared_seed_budget,
              "retained_shared_pool_indices": sorted(retained_indices),
              "ratio_prefits": prefit_records,
              "retained_shared_ratios": retained_ratios, "infeasible_ratios": skipped_ratios,
              "inner_candidates_per_family": {name: len(values) for name, values in candidates.items()},
              "unique_full_refits": len(refits), "frame": asdict(frame),
              "inner_prefix_samples": split,
              "interpretation": "Finite data-only search; candidate omission and local optima remain possible"}
    return refits, policies, search


def trend_forecast(training_times: FloatArray, training_values: FloatArray,
                   future_times: FloatArray, config: Config) -> FloatArray:
    y, mean, scale = scale_training(training_values)
    center = float((training_times[0]+training_times[-1])/2)
    span = float((training_times[-1]-training_times[0])/2)
    matrix = np.column_stack((np.ones(len(training_times)), (training_times-center)/span))
    gram = matrix.T@matrix
    gram[1, 1] += config.ridge_per_sample*len(matrix)*config.slope_ridge_multiplier
    coefficients = np.linalg.solve(gram, matrix.T@y)
    future = np.column_stack((np.ones(len(future_times)), (future_times-center)/span))
    return mean+(future@coefficients)*scale


def baseline_complexities(training_times: FloatArray, values: FloatArray, config: Config) -> dict:
    """Description preferences for the actual baseline fits, on the same scale."""
    z, _, _ = scale_training(values)
    n, channels = values.shape
    center = (training_times[0]+training_times[-1])/2
    span = (training_times[-1]-training_times[0])/2
    trend = np.column_stack((np.ones(n), (training_times-center)/span))
    raw = trend.T@trend
    regularized = raw.copy()
    regularized[1, 1] += config.ridge_per_sample*n*config.slope_ridge_multiplier
    trend_df = float(np.trace(np.linalg.solve(regularized, raw)))
    ar_df = 0.0
    order = config.ar_order
    for c in range(channels):
        x = np.column_stack([np.ones(n-order)]+[z[order-k-1:-k-1, c] for k in range(order)])
        raw = x.T@x
        regularized = raw.copy()
        regularized[np.diag_indices_from(regularized)] += .01*len(x)
        regularized[0, 0] -= .01*len(x)
        ar_df += float(np.trace(np.linalg.solve(regularized, raw)))
    result = {}
    for name, total_df, bits in (("mean", float(channels), 3),
                                 ("ar", ar_df, 3+gamma_bits(order)),
                                 ("trend", channels*trend_df, 3)):
        result[name] = {"total_linear_effective_df": total_df, "structural_bits": bits,
                        "normalization_samples": n, "channel_count": channels,
                        "normalized_complexity": (2*total_df+2*math.log(2)*bits)/(n*channels)}
    return result


def family_ablations(fit: Fit, training_times: FloatArray, observations: FloatArray,
                     future_times: FloatArray, config: Config
                     ) -> tuple[list[FloatArray], list[int]]:
    if fit.spec.kind != "separate":
        return [], []
    matrix, _ = design(training_times, fit.spec, fit.parameters, fit.frame, False)
    future, _ = design(future_times, fit.spec, fit.parameters, fit.frame, False)
    y = (observations-fit.mean)/fit.scale
    singular = np.linalg.svd(matrix, compute_uv=False)
    threshold = singular[0]*1e-10
    full_rank = int(np.sum(singular > threshold))
    weights = penalty_weights(fit.spec, config)
    offset = 1+fit.spec.wave_degree
    predictions, ranks = [], []
    for orders in fit.spec.orders:
        width = 2*len(orders)*(1+fit.spec.wave_degree)
        keep = [i for i in range(matrix.shape[1]) if not offset <= i < offset+width]
        x = matrix[:, keep]
        gram = x.T@x
        gram[np.diag_indices_from(gram)] += config.ridge_per_sample*len(x)*weights[keep]
        coefficients = np.linalg.solve(gram, x.T@y)
        predictions.append(fit.mean+(future[:, keep]@coefficients)*fit.scale)
        ranks.append(full_rank-int(np.sum(np.linalg.svd(x, compute_uv=False) > threshold)))
        offset += width
    return predictions, ranks


def predictive_state(history: list[dict], current_fits: dict, mapping: dict[str, str],
                      policy_key: str, config: Config) -> dict:
    recent = history[-config.history_blocks:]
    if len(recent) < config.minimum_history_blocks:
        return {"outcome": "warming", "matured_blocks": len(recent)}
    average = {name: float(np.mean([r["policies"][policy_key]["losses"][name] for r in recent]))
               for name in FAMILIES}
    baseline = min(float(np.mean([r["baseline_losses"][name] for r in recent]))
                   for name in ("mean", "ar", "trend"))
    if baseline <= config.numerical_loss_floor:
        return {"outcome": "unresolved", "matured_blocks": len(recent),
                "reason": "baseline_error_at_numerical_floor"}
    shared = min((f for f in FAMILIES if not f.startswith("separate")), key=average.__getitem__)
    separate = min((f for f in FAMILIES if f.startswith("separate")), key=average.__getitem__)
    needed = int(math.ceil(config.consistent_fraction*len(recent)-1e-12))
    consistent = {name: sum(r["policies"][policy_key]["losses"][name] <=
                            (1-config.baseline_gain)*min(r["baseline_losses"].values()) for r in recent)
                  for name in (shared, separate)}
    cycles = {name: min(current_fits[mapping[name]]["observed_base_cycles"]) >= config.minimum_base_cycles
              for name in (shared, separate)}
    sufficient = {name: average[name] <= (1-config.baseline_gain)*baseline and
                         consistent[name] >= needed and cycles[name]
                  for name in (shared, separate)}
    weaker_gains = []
    for row in recent:
        selected_fit = row["policies"][policy_key]["family_fits"][separate]
        weaker_gains.append(min(row["fits"][selected_fit]["future_ablation_losses"])
                            -row["policies"][policy_key]["losses"][separate])
    mean_gain = float(np.mean(weaker_gains))
    supported = sum(gain >= max(config.numerical_loss_floor,
                               config.ablation_gain*min(row["baseline_losses"].values()))
                    for gain, row in zip(weaker_gains, recent, strict=True))
    rank_ok = min(current_fits[mapping[separate]]["conditional_rank_per_family"]) > 0
    additional = (sufficient[separate] and rank_ok and supported >= needed and
                  mean_gain >= max(config.numerical_loss_floor, config.ablation_gain*baseline) and
                  average[separate] <= (1-config.additional_phase_gain)*average[shared])
    return {"outcome": "additional_phase_forecast_gain" if additional else (
                "one_phase_forecast_gain" if sufficient[shared] else "unresolved"),
            "matured_blocks": len(recent), "best_one_phase_family": shared,
            "best_separate_family": separate, "baseline_mean_loss": baseline,
            "one_phase_mean_loss": average[shared], "separate_mean_loss": average[separate],
            "consistent_blocks": consistent, "required_consistent_blocks": needed,
            "current_cycle_coverage": cycles, "mean_weaker_family_ablation_gain": mean_gain,
            "blocks_with_both_families_supported": supported,
            "interpretation": "Uncalibrated predictive gain; affine waveforms can absorb phase drift"}


def replay(times: FloatArray, observations: FloatArray, config: Config = Config(),
           origins: list[int] | None = None) -> dict:
    dt = validate_observations(times, observations)
    train = hop_count(config.train_seconds, dt)
    horizon = hop_count(config.horizon_seconds, dt)
    stride = hop_count(config.stride_seconds, dt)
    if stride < horizon:
        raise ValueError("Forecast blocks must mature before the next decision")
    if origins is None:
        origins = list(range(train-1, len(times)-horizon, stride))
    if any(b-a < horizon for a, b in zip(origins, origins[1:])):
        raise ValueError("Origins must increase with disjoint forecast blocks")
    names = ("mean", "ar", "trend", *FAMILIES)
    baseline_names = ("mean", "ar", "trend")
    records = []
    for origin in origins:
        if origin < train-1 or origin+horizon >= len(times):
            raise ValueError("Origin outside complete training/forecast support")
        training_times = times[origin-train+1:origin+1]
        training_values = observations[origin-train+1:origin+1]
        future_times = times[origin+1:origin+horizon+1]
        fits, mappings, search = fit_families(training_times, training_values, config)
        forecasts = {key: fit.predict(future_times) for key, fit in fits.items()}
        baselines = {"mean": np.broadcast_to(training_values.mean(axis=0),
                                             (horizon, observations.shape[1])),
                     "ar": ar_forecast(training_values, horizon, config.ar_order),
                     "trend": trend_forecast(training_times, training_values, future_times, config)}
        baseline_costs = baseline_complexities(training_times, training_values, config)
        details = {key: fit.record(training_times, future_times, config) for key, fit in fits.items()}
        ablations = {}
        for key, fit in fits.items():
            if fit.spec.kind == "separate":
                predictions, ranks = family_ablations(fit, training_times, training_values, future_times, config)
                details[key]["conditional_rank_per_family"] = ranks
                ablations[key] = predictions
        history = records[-config.history_blocks:]
        mature = len(history) >= config.minimum_history_blocks
        baseline_selected = min(baseline_names, key=lambda name: np.mean(
            [r["baseline_losses"][name] for r in history])) if mature else "mean"
        legacy_selected = min(("mean", "ar"), key=lambda name: np.mean(
            [r["baseline_losses"][name] for r in history])) if mature else "mean"
        policies = {}
        for weight in config.complexity_weights:
            key = weight_key(weight)
            mapping = mappings[key]
            scores = {}
            for name in names:
                terms = []
                for row in history:
                    if name in baseline_names:
                        loss = row["baseline_losses"][name]
                        cost = row["baseline_complexities"][name]["normalized_complexity"]
                    else:
                        loss = row["policies"][key]["losses"][name]
                        fit_key = row["policies"][key]["family_fits"][name]
                        cost = row["fits"][fit_key]["full_complexity"]["normalized_complexity"]
                    terms.append(loss+weight*cost)
                scores[name] = float(np.mean(terms)) if terms else None
            selected = min(names, key=lambda name: scores[name]) if mature else "mean"
            restricted = min(baseline_names, key=lambda name: scores[name]) if mature else "mean"
            evidence = predictive_state(records, details, mapping, key, config)
            policies[key] = {"complexity_weight": weight, "family_fits": mapping,
                             "selected": selected, "baseline_selected": restricted,
                             "historical_penalized_scores": scores, "predictive_evidence": evidence}

        # Future observations are accessed after every issued fit, baseline,
        # structural preference, model choice and evidence state already exists.
        actual = observations[origin+1:origin+horizon+1]
        _, _, scale = scale_training(training_values)
        fit_losses = {key: float(np.mean(((actual-prediction)/scale)**2))
                      for key, prediction in forecasts.items()}
        baseline_losses = {key: float(np.mean(((actual-prediction)/scale)**2))
                           for key, prediction in baselines.items()}
        for key, predictions in ablations.items():
            details[key]["future_ablation_losses"] = [float(np.mean(((actual-p)/scale)**2))
                                                       for p in predictions]
        for policy in policies.values():
            losses = {name: fit_losses[key] for name, key in policy["family_fits"].items()}
            policy["losses"] = losses
            chosen = policy["selected"]
            policy["selected_loss"] = baseline_losses[chosen] if chosen in baseline_names else losses[chosen]
            policy["baseline_selected_loss"] = baseline_losses[policy["baseline_selected"]]
        records.append({"origin": origin, "time_seconds": float(times[origin]),
                        "forecast_end_seconds": float(future_times[-1]),
                        "selection_used_matured_blocks": len(history), "search": search,
                        "fits": details, "policies": policies, "fit_losses": fit_losses,
                        "baseline_losses": baseline_losses, "baseline_complexities": baseline_costs,
                        "baseline_selected": baseline_selected,
                        "baseline_selected_loss": baseline_losses[baseline_selected],
                        "legacy_mean_ar_selected": legacy_selected,
                        "legacy_mean_ar_selected_loss": baseline_losses[legacy_selected],
                        "baseline_forecasts": {name: values.tolist() for name, values in baselines.items()},
                        "forecast_first": {key: values[0].tolist() for key, values in forecasts.items()},
                        "forecast_last": {key: values[-1].tolist() for key, values in forecasts.items()}})
    if not records:
        raise ValueError("No complete evaluation blocks")
    mature_records = [r for r in records if r["selection_used_matured_blocks"] >= config.minimum_history_blocks]
    summary = {"origins": len(records), "mature_origins": len(mature_records),
               "primary_complexity_weight": config.primary_complexity_weight,
               "mature_baseline_selector_nmse": (float(np.mean([r["baseline_selected_loss"]
                                                               for r in mature_records])) if mature_records else None),
               "mature_legacy_mean_ar_selector_nmse": (float(np.mean([r["legacy_mean_ar_selected_loss"]
                                                                     for r in mature_records])) if mature_records else None),
               "mature_fixed_baseline_nmse": {name: (float(np.mean([r["baseline_losses"][name]
                                                                    for r in mature_records]))
                                                     if mature_records else None) for name in baseline_names},
               "policies": {}}
    for key in mappings:
        rows = [r["policies"][key] for r in mature_records]
        summary["policies"][key] = {
            "mature_selected_nmse": float(np.mean([r["selected_loss"] for r in rows])) if rows else None,
            "mature_penalized_baseline_selector_nmse": float(np.mean([r["baseline_selected_loss"] for r in rows])) if rows else None,
            "mature_model_nmse": {name: (float(np.mean([r["losses"][name] for r in rows]))
                                        if rows else None) for name in FAMILIES},
            "mature_selections": {name: sum(r["selected"] == name for r in rows) for name in names},
            "mature_evidence_states": {state: sum(r["predictive_evidence"]["outcome"] == state for r in rows)
                                       for state in ("unresolved", "one_phase_forecast_gain", "additional_phase_forecast_gain")}}
    return {"schema": "nonlinear-rhythm-forecast/1", "config": asdict(config),
            "ratio_catalogue": RATIOS,
            "interpretation": "Predictive representations; nonlinear timing and affine waveform gauges remain ambiguous",
            "summary": summary, "records": records}

