"""Independent numerical checks for the offline nonlinear rhythm comparator.

These test defined representations and causal mechanics without requiring a
particular causal interpretation to win a predictive comparison.
"""
from __future__ import annotations

import copy
from dataclasses import replace
import inspect
import itertools
import unittest

import numpy as np

import nonlinear_rhythm_models as models
from mixed_rhythm_fixtures import make_fixture, transform_channels


FRAME = models.Frame(start=7., span=14., wave_center=13., wave_scale=6.)
CONFIG = models.Config()
SMALL_CONFIG = replace(
    CONFIG, proposals_per_ratio=1, screening_relative_slopes=(0.,), shared_seed_budget=2,
    separate_seed_budget=1, periodic_seed_budget=1, optimizer_iterations=25,
    template_harmonics=(16,), complexity_weights=(0., 1.), minimum_history_blocks=1,
    history_blocks=3,
)


def issued_fields(record: dict) -> dict:
    result = copy.deepcopy(record)
    for key in ("fit_losses", "baseline_losses", "baseline_selected_loss", "legacy_mean_ar_selected_loss"):
        result.pop(key)
    for fit in result["fits"].values():
        fit.pop("future_ablation_losses", None)
    for policy in result["policies"].values():
        for key in ("losses", "selected_loss", "baseline_selected_loss"):
            policy.pop(key)
    return result


def shared_spec(degree: int, wave: int, ratio: tuple[int, int] = (3, 4)) -> models.Spec:
    return models.Spec("shared", degree, wave,
                       tuple(tuple(order * h for h in range(1, 5)) for order in ratio), ratio)


def separate_spec(degree: int, wave: int) -> models.Spec:
    return models.Spec("separate", degree, wave, ((1, 2, 3, 4), (1, 2, 3, 4)))


def independent_penalty(spec: models.Spec, config: models.Config) -> np.ndarray:
    """Construct the declared block penalty without calling penalty_weights."""
    global_width = 1 + spec.wave_degree
    result = [0.] if global_width == 1 else [0., config.slope_ridge_multiplier]
    for harmonics in spec.orders:
        result.extend(np.ones(2 * len(harmonics)))
        if spec.wave_degree:
            result.extend(np.full(2 * len(harmonics), config.slope_ridge_multiplier))
    return np.asarray(result)


def augmented_system(matrix: np.ndarray, spec: models.Spec,
                     config: models.Config) -> np.ndarray:
    diagonal = np.sqrt(config.ridge_per_sample * len(matrix) * independent_penalty(spec, config))
    return np.vstack((matrix, np.diag(diagonal)))


def independent_cubic_projection(times: np.ndarray, controls: np.ndarray,
                                 frame: models.Frame) -> np.ndarray:
    elapsed = times - frame.start
    a, b, c = controls
    target = a * elapsed + (b - a) * elapsed ** 2 / frame.span
    target += (a - 2 * b + c) * elapsed ** 3 / (3 * frame.span ** 2)
    polynomial = np.polynomial.polynomial.polyfit(elapsed, target, 2)
    return np.array([polynomial[1], polynomial[1] + 2 * polynomial[2] * frame.span])


class PolynomialAndBasisChecks(unittest.TestCase):
    def test_cubic_seed_projection_matches_free_constant_power_polynomial_fit(self):
        # Only the inner prefix enters the projection, although its rate-control
        # frame also covers validation/future timestamps. The free phase constant
        # is subsequently absorbed by the fitted Fourier coefficients.
        times = np.linspace(7., 15.8, 181)
        controls = np.array([.6, 1.4, .8])
        expected = independent_cubic_projection(times, controls, FRAME)
        actual = models.project_cubic_to_quadratic(times, controls, FRAME)
        np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-13)
        target = models.phase_basis(times, 3, FRAME) @ controls
        projected = models.phase_basis(times, 2, FRAME) @ actual
        residual = target - projected
        residual -= residual.mean()
        elapsed = times - FRAME.start
        np.testing.assert_allclose(np.array([np.sum(residual), residual @ elapsed, residual @ (elapsed ** 2)]),
                                   np.zeros(3), atol=8e-10)
        forced_origin, *_ = np.linalg.lstsq(models.phase_basis(times, 2, FRAME), target, rcond=None)
        self.assertGreater(float(np.linalg.norm(actual - forced_origin)), 1e-4)
        elevated = np.array([.7, .9, 1.1])
        np.testing.assert_allclose(models.project_cubic_to_quadratic(times, elevated, FRAME), [.7, 1.1],
                                   atol=3e-13, rtol=3e-13)

    def test_integrated_basis_matches_known_power_polynomial(self):
        times = np.linspace(FRAME.start, FRAME.start + FRAME.span, 151)
        center = 12.5
        for degree in (2, 3):
            with self.subTest(degree=degree):
                curvature = .0017 if degree == 3 else 0.

                def rate(t):
                    return 1.1 + .024 * (t - center) + curvature * (t - center) ** 2

                def primitive(t):
                    return 1.1 * t + .012 * (t - center) ** 2 + curvature / 3 * (t - center) ** 3

                start, end = FRAME.start, FRAME.start + FRAME.span
                controls = ([rate(start), rate(end)] if degree == 2 else
                            [rate(start), rate(start) + FRAME.span * (.024 + 2 * curvature * (start - center)) / 2,
                             rate(end)])
                np.testing.assert_allclose(models.rate_basis(times, degree, FRAME) @ controls,
                                           rate(times), atol=8e-16, rtol=2e-15)
                np.testing.assert_allclose(models.phase_basis(times, degree, FRAME) @ controls,
                                           primitive(times) - primitive(start), atol=8e-15, rtol=2e-15)
                np.testing.assert_allclose(models.phase_basis(times, degree, FRAME).sum(axis=1),
                                           times - start, atol=4e-15)

    def test_degree_elevation_preserves_rates_phases_and_forward_predictions(self):
        times = np.linspace(FRAME.start, FRAME.start + FRAME.span, 163)
        rng = np.random.default_rng(531)
        for wave in (0, 1):
            for spec2, parameters in ((shared_spec(2, wave), np.array([.65, .94])),
                                     (separate_spec(2, wave), np.array([1.2, 1.8, 2.7, 2.3]))):
                with self.subTest(kind=spec2.kind, wave=wave):
                    spec3 = replace(spec2, phase_degree=3)
                    elevated = models.elevate(parameters, spec2.phase_count)
                    expected = np.asarray([[a, .5 * (a + b), b]
                                           for a, b in parameters.reshape(-1, 2)]).ravel()
                    np.testing.assert_array_equal(elevated, expected)
                    for group in range(spec2.phase_count):
                        low, high = parameters[2 * group:2 * group + 2], elevated[3 * group:3 * group + 3]
                        np.testing.assert_allclose(models.rate_basis(times, 2, FRAME) @ low,
                                                   models.rate_basis(times, 3, FRAME) @ high, atol=2e-15)
                        np.testing.assert_allclose(models.phase_basis(times, 2, FRAME) @ low,
                                                   models.phase_basis(times, 3, FRAME) @ high, atol=2e-14)
                    low_matrix, _ = models.design(times, spec2, parameters, FRAME)
                    high_matrix, _ = models.design(times, spec3, elevated, FRAME)
                    coefficients = rng.normal(size=(low_matrix.shape[1], 3))
                    np.testing.assert_allclose(low_matrix @ coefficients, high_matrix @ coefficients,
                                               atol=8e-12, rtol=2e-12)

    def test_rate_extrema_include_between_sample_vertices_and_clip_to_requested_interval(self):
        frame = models.Frame(10., 7., 13., 3.)
        # Rate = 1 + 16u - 15u^2. Its maximum is at u=8/15,
        # between the endpoints and deliberately off a regular tenth-step grid.
        controls = np.array([1., 9., 2.])
        lower, upper = models.rate_extrema(controls, 3, frame, 10., 17.)
        self.assertAlmostEqual(lower, 1., places=13)
        self.assertAlmostEqual(upper, 1. + 64. / 15., places=13)
        self.assertGreater(upper, max(controls[0], controls[-1]))
        # A convex rate can be negative internally despite positive endpoints.
        lower, upper = models.rate_extrema(np.array([1., -3., 1.]), 3, frame, 10., 17.)
        self.assertAlmostEqual(lower, -1., places=13)
        self.assertAlmostEqual(upper, 1., places=13)
        first, last = 10., 10.7
        lower, upper = models.rate_extrema(controls, 3, frame, first, last)
        self.assertAlmostEqual(lower, 1., places=13)
        self.assertAlmostEqual(upper, 1. + 16 * .1 - 15 * .1 ** 2, places=13)
        for degree, controls in ((2, np.array([1.2, 2.4])), (3, np.array([1.2, 1.8, 2.4]))):
            low, high = models.rate_extrema(controls, degree, frame, 10., 17.)
            np.testing.assert_allclose((low, high), (1.2, 2.4), atol=1e-15)

    def test_affine_fourier_design_matches_scalar_hand_calculation(self):
        frame = models.Frame(2., 5., 4., 2.)
        times = np.array([2., 2.3, 3.7, 4.8, 6.7, 7.])
        spec = models.Spec("separate", 3, 1, ((1, 2), (1,)))
        controls = np.array([.7, .7, .7, 1.3, 1.3, 1.3])
        matrix, _ = models.design(times, spec, controls, frame)
        # Intercept/trend; group 1 static then slopes; group 2 likewise.
        coefficients = np.array([.4, -.2, 1., .3, -.7, .2, .1, -.15, .25, .05,
                                 -.3, .8, .2, -.1])
        expected = []
        for t in times:
            x = (t - 4.) / 2.
            phase1, phase2 = 2 * np.pi * .7 * (t - 2.), 2 * np.pi * 1.3 * (t - 2.)
            expected.append(.4 - .2 * x + (1. + .1 * x) * np.cos(phase1)
                            + (.3 - .15 * x) * np.sin(phase1)
                            + (-.7 + .25 * x) * np.cos(2 * phase1)
                            + (.2 + .05 * x) * np.sin(2 * phase1)
                            + (-.3 + .2 * x) * np.cos(phase2)
                            + (.8 - .1 * x) * np.sin(phase2))
        np.testing.assert_allclose(matrix @ coefficients, expected, atol=1e-14, rtol=1e-14)

    def test_time_translation_preserves_fixed_frame_representation(self):
        times = np.linspace(7., 21., 129)
        offset = 16.
        shifted = replace(FRAME, start=FRAME.start + offset, wave_center=FRAME.wave_center + offset)
        spec = separate_spec(3, 1)
        parameters = np.array([1.4, 1.8, 1.3, 2.2, 1.7, 2.5])
        original, original_derivatives = models.design(times, spec, parameters, FRAME)
        translated, derivatives = models.design(times + offset, spec, parameters, shifted)
        np.testing.assert_array_equal(translated, original)
        for actual, expected in zip(derivatives, original_derivatives, strict=True):
            np.testing.assert_array_equal(actual, expected)


class ProfileAndComplexityChecks(unittest.TestCase):
    def test_ridge_profile_gradient_and_penalty_match_augmented_least_squares(self):
        rng = np.random.default_rng(343)
        times = np.linspace(7., 19., 157)
        values = rng.normal(size=(len(times), 3))
        values[:, 0] += np.sin(2 * np.pi * .83 * times)
        config = replace(CONFIG, ridge_per_sample=.035, slope_ridge_multiplier=7.)
        cases = [(shared_spec(degree, wave, (1, 2)), np.linspace(.67, .83, degree))
                 for degree in (2, 3) for wave in (0, 1)]
        cases += [(separate_spec(degree, wave), np.r_[np.linspace(.9, 1.1, degree),
                                                               np.linspace(1.43, 1.31, degree)])
                  for degree in (2, 3) for wave in (0, 1)]
        cases += [(models.Spec("periodic", 3, 0, (tuple(range(1, 9)),)), np.array([.31, .35, .29]))]
        for spec, parameters in cases:
            with self.subTest(family=spec.family):
                loss, beta, residual, gradient = models.profile(times, values, spec, parameters, FRAME, config)
                matrix, _ = models.design(times, spec, parameters, FRAME)
                np.testing.assert_array_equal(models.penalty_weights(spec, config),
                                              independent_penalty(spec, config))
                augmented = augmented_system(matrix, spec, config)
                targets = np.vstack((values, np.zeros((matrix.shape[1], values.shape[1]))))
                direct, *_ = np.linalg.lstsq(augmented, targets, rcond=None)
                np.testing.assert_allclose(beta, direct, rtol=3e-11, atol=3e-12)
                np.testing.assert_allclose(residual, values - matrix @ direct, rtol=2e-12, atol=3e-12)
                self.assertAlmostEqual(loss, float(np.sum((targets - augmented @ direct) ** 2) / values.size),
                                       places=12)
                finite_difference = []
                for index in range(len(parameters)):
                    step = 2e-7
                    plus, minus = parameters.copy(), parameters.copy()
                    plus[index] += step
                    minus[index] -= step
                    finite_difference.append((models.profile(times, values, spec, plus, FRAME, config)[0]
                                              - models.profile(times, values, spec, minus, FRAME, config)[0]) / (2 * step))
                np.testing.assert_allclose(gradient, finite_difference, rtol=4e-5, atol=5e-7)

    def test_shared_and_nested_separate_keep_duplicate_columns_and_identical_ridge_fit(self):
        rng = np.random.default_rng(352)
        times = np.linspace(7., 19., 181)
        values = rng.normal(size=(len(times), 4))
        for ratio, degree, wave in itertools.product(((1, 2), (3, 4)), (2, 3), (0, 1)):
            with self.subTest(ratio=ratio, degree=degree, wave=wave):
                shared, separate = shared_spec(degree, wave, ratio), separate_spec(degree, wave)
                base = np.linspace(.64, .77, degree)
                independent = np.concatenate((ratio[0] * base, ratio[1] * base))
                shared_matrix, _ = models.design(times, shared, base, FRAME)
                separate_matrix, _ = models.design(times, separate, independent, FRAME)
                self.assertEqual(shared_matrix.shape[1], 1 + wave + 16 * (1 + wave))
                np.testing.assert_allclose(shared_matrix, separate_matrix, atol=5e-13, rtol=5e-13)
                if ratio == (1, 2):
                    self.assertLess(np.linalg.matrix_rank(shared_matrix), shared_matrix.shape[1])
                a = models.profile(times, values, shared, base, FRAME, CONFIG)
                b = models.profile(times, values, separate, independent, FRAME, CONFIG)
                self.assertAlmostEqual(a[0], b[0], places=12)
                np.testing.assert_allclose(a[1], b[1], atol=8e-12, rtol=2e-11)
                self.assertAlmostEqual(models.effective_df(shared_matrix, shared, CONFIG),
                                       models.effective_df(separate_matrix, separate, CONFIG), places=10)
                # The shared derivative follows both constituent parameter blocks.
                expected_gradient = ratio[0] * b[3][:degree] + ratio[1] * b[3][degree:]
                np.testing.assert_allclose(a[3], expected_gradient, atol=2e-11, rtol=2e-10)

    def test_source_and_channel_permutation_preserve_profile_and_complexity(self):
        rng = np.random.default_rng(51)
        times = np.linspace(7., 19., 159)
        values = rng.normal(size=(len(times), 3))
        spec = separate_spec(3, 1)
        parameters = np.array([1.1, 1.3, 1.4, 2.2, 2.7, 2.1])
        source_permuted = np.r_[parameters[3:], parameters[:3]]
        permutation = [2, 0, 1]
        first = models.profile(times, values, spec, parameters, FRAME, CONFIG)
        second = models.profile(times, values[:, permutation], spec, source_permuted, FRAME, CONFIG)
        self.assertAlmostEqual(first[0], second[0], places=13)
        np.testing.assert_allclose(second[3], np.r_[first[3][3:], first[3][:3]], atol=2e-12)
        width, global_columns = 16, 2
        columns = list(range(global_columns)) + list(range(global_columns + width, global_columns + 2 * width))
        columns += list(range(global_columns, global_columns + width))
        np.testing.assert_allclose(second[1], first[1][columns][:, permutation], atol=3e-13, rtol=3e-12)
        original_matrix, _ = models.design(times, spec, parameters, FRAME)
        changed_matrix, _ = models.design(times, spec, source_permuted, FRAME)
        original = models.complexity_components(original_matrix, spec, 3, CONFIG)
        changed = models.complexity_components(changed_matrix, spec, 3, CONFIG)
        self.assertAlmostEqual(original["normalized_complexity"], changed["normalized_complexity"], places=13)

    def test_effective_df_and_complexity_match_independent_hat_matrix(self):
        times = np.linspace(7., 19., 143)
        config = replace(CONFIG, ridge_per_sample=.025, slope_ridge_multiplier=6.)
        spec = shared_spec(3, 1, (1, 2))
        matrix, _ = models.design(times, spec, np.array([.72, .68, .8]), FRAME)
        augmented = augmented_system(matrix, spec, config)
        target = np.vstack((np.eye(len(times)), np.zeros((matrix.shape[1], len(times)))))
        response_map, *_ = np.linalg.lstsq(augmented, target, rcond=None)
        independent_df = float(np.trace(matrix @ response_map))
        self.assertAlmostEqual(models.effective_df(matrix, spec, config), independent_df, places=11)
        self.assertGreater(independent_df, 1.)
        self.assertLess(independent_df, np.linalg.matrix_rank(matrix))
        components = models.complexity_components(matrix, spec, 5, config)
        # Shared H4 has 5 header bits, gamma(4)=5, gamma(1)=1,
        # gamma(2)=3. The nonlinear dimension is one three-control phase.
        self.assertEqual(components["structural_bits"], 14)
        self.assertEqual(components["nonlinear_parameter_count"], 3)
        expected = (2 * 5 * independent_df + 3 * np.log(len(times)) + 2 * np.log(2) * 14) / (len(times) * 5)
        self.assertAlmostEqual(components["normalized_complexity"], expected, places=13)

    def test_ratio_code_is_canonical_and_dense_support_is_charged(self):
        self.assertEqual([models.gamma_bits(n) for n in range(1, 9)], [1, 3, 3, 5, 5, 5, 5, 7])
        for p, q in ((3, 4), (4, 3), (6, 8), (8, 6)):
            self.assertEqual(models.canonical_ratio(p, q), (3, 4))
            self.assertEqual(models.structural_bits(shared_spec(3, 1, (p, q))), 18)
        self.assertGreater(models.structural_bits(shared_spec(3, 1, (9, 13))),
                           models.structural_bits(shared_spec(3, 1, (3, 4))))
        times = np.linspace(7., 19., 563)
        costs = []
        for h in (16, 36, 52):
            spec = models.Spec("periodic", 3, 0, (tuple(range(1, h + 1)),))
            matrix, _ = models.design(times, spec, np.array([.28, .31, .29]), FRAME)
            cost = models.complexity_components(matrix, spec, 6, CONFIG)
            costs.append(cost["normalized_complexity"])
            self.assertGreater(cost["structural_bits"], 0)
        self.assertTrue(all(a < b for a, b in zip(costs, costs[1:])))
        for invalid in (0, -1):
            with self.assertRaises(ValueError):
                models.gamma_bits(invalid)
            with self.assertRaises(ValueError):
                models.canonical_ratio(invalid, 3)

    def test_bernstein_control_bounds_cover_continuous_harmonic_rates(self):
        times = np.linspace(FRAME.start, FRAME.start + FRAME.span, 113)
        specs = [shared_spec(degree, wave, ratio)
                 for ratio, degree, wave in itertools.product(((1, 2), (3, 4), (9, 13)), (2, 3), (0, 1))]
        specs += [separate_spec(degree, wave) for degree, wave in itertools.product((2, 3), (0, 1))]
        specs += [models.Spec("periodic", 3, 0, (tuple(range(1, h + 1)),)) for h in (16, 36, 52)]
        for spec in specs:
            with self.subTest(family=spec.family, ratio=spec.ratio):
                bounds = models.bounds_for(spec, CONFIG)
                self.assertEqual(len(bounds), spec.phase_degree * spec.phase_count)
                for owner in range(spec.phase_count):
                    local_bounds = bounds[owner * spec.phase_degree:(owner + 1) * spec.phase_degree]
                    orders = [spec.orders[owner]] if spec.kind == "separate" else spec.orders
                    top = max(max(group) for group in orders)
                    for controls in itertools.product(*local_bounds):
                        minimum, maximum = models.rate_extrema(np.asarray(controls), spec.phase_degree,
                                                               FRAME, float(times[0]), float(times[-1]))
                        self.assertGreater(minimum, 0.)
                        self.assertLessEqual(maximum * top, CONFIG.maximum_frequency + 1e-12)
                        rates = models.rate_basis(times, spec.phase_degree, FRAME) @ controls
                        self.assertGreaterEqual(float(rates.min()), minimum - 1e-12)
                        self.assertLessEqual(float(rates.max()), maximum + 1e-12)
                        if spec.kind == "shared":
                            for order in spec.ratio:
                                self.assertGreaterEqual(minimum * order, CONFIG.source_bounds[0] - 1e-12)
                                self.assertLessEqual(maximum * order, CONFIG.source_bounds[1] + 1e-12)

    def test_affine_trend_baseline_matches_raw_unit_closed_form(self):
        times = np.linspace(7., 19., 151)
        future = np.linspace(19.02, 21., 61)
        values = np.column_stack((.3 * times + np.sin(.7 * times),
                                  8. - .4 * times + .2 * np.cos(.5 * times)))
        config = replace(CONFIG, ridge_per_sample=.06, slope_ridge_multiplier=3.)
        forecast = models.trend_forecast(times, values, future, config)
        center, scale = (times[0] + times[-1]) / 2, (times[-1] - times[0]) / 2
        x, future_x = (times - center) / scale, (future - center) / scale
        centered = x - x.mean()
        slope = centered @ (values - values.mean(axis=0)) / (
            centered @ centered + config.ridge_per_sample * len(times) * config.slope_ridge_multiplier)
        expected = values.mean(axis=0) + (future_x - x.mean())[:, None] * slope
        np.testing.assert_allclose(forecast, expected, atol=3e-14, rtol=3e-14)

    def test_family_ablation_distinguishes_crossing_cubic_rates_from_duplicate_basis(self):
        times, future = np.linspace(7., 19., 241), np.linspace(19.02, 21., 47)
        values = np.column_stack((np.sin(3. * times), np.cos(7. * times)))
        for wave in (0, 1):
            spec = separate_spec(3, wave)
            for controls, expected_rank in ((np.array([1., 3., 1., 3., 1., 3.]), 8 * (1 + wave)),
                                             (np.array([1., 3., 1., 1., 3., 1.]), 0)):
                with self.subTest(wave=wave, rank=expected_rank):
                    loss, coefficients, _, _ = models.profile(times, values, spec, controls, FRAME, CONFIG)
                    fit = models.Fit(spec, controls, coefficients, FRAME, np.zeros(2), np.ones(2),
                                     loss, 0., {}, True)
                    _, ranks = models.family_ablations(fit, times, values, future, CONFIG)
                    self.assertEqual(ranks, [expected_rank, expected_rank])

    def test_predictive_evidence_requires_matured_distinct_contributions_and_positive_baseline(self):
        config = replace(CONFIG, minimum_history_blocks=3)
        mapping = {name: f"{name}:candidate0" for name in models.FAMILIES}
        current = {key: {"observed_base_cycles": [4.], "conditional_rank_per_family": [8, 8]}
                   for key in mapping.values()}
        losses = {name: (.4 if name.startswith("separate") else .6) for name in models.FAMILIES}
        record = {
            "baseline_losses": {"mean": 1., "ar": .9, "trend": .95},
            "policies": {"1": {"losses": losses, "family_fits": mapping}},
            "fits": {key: {"future_ablation_losses": [.7, .7]} for key in mapping.values()},
        }
        history = [copy.deepcopy(record) for _ in range(3)]
        self.assertEqual(models.predictive_state(history[:2], current, mapping, "1", config)["outcome"], "warming")
        supported = models.predictive_state(history, current, mapping, "1", config)
        self.assertEqual(supported["outcome"], "additional_phase_forecast_gain")
        weak = copy.deepcopy(history)
        for previous in weak:
            for key in mapping.values():
                previous["fits"][key]["future_ablation_losses"] = [10.4, .4]
        original = models.predictive_state(weak, current, mapping, "1", config)
        self.assertEqual(original["outcome"], "one_phase_forecast_gain")
        for key in mapping.values():
            weak[1]["fits"][key]["future_ablation_losses"].reverse()
        self.assertEqual(models.predictive_state(weak, current, mapping, "1", config), original)
        duplicate = copy.deepcopy(current)
        for name in models.FAMILIES:
            if name.startswith("separate"):
                duplicate[mapping[name]]["conditional_rank_per_family"] = [8, 0]
        self.assertEqual(models.predictive_state(history, duplicate, mapping, "1", config)["outcome"],
                         "one_phase_forecast_gain")
        for value in (0., 1e12):
            contaminated = copy.deepcopy(current)
            for fit in contaminated.values():
                fit["future_ablation_losses"] = [value, value]
                fit["future_loss"] = value
            self.assertEqual(models.predictive_state(history, contaminated, mapping, "1", config), supported)
        zero = copy.deepcopy(history)
        for previous in zero:
            previous["baseline_losses"] = {name: 0. for name in previous["baseline_losses"]}
            previous["policies"]["1"]["losses"] = {name: 0. for name in models.FAMILIES}
            for fit in previous["fits"].values():
                fit["future_ablation_losses"] = [0., 0.]
        self.assertEqual(models.predictive_state(zero, current, mapping, "1", config)["outcome"], "unresolved")


class FittedAndCausalChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = make_fixture("shared_3_4", seed=343, seconds=20.)
        cls.training_count, cls.horizon, cls.stride = 563, 47, 94
        cls.origins = [cls.training_count - 1, cls.training_count - 1 + cls.stride]
        cls.times = cls.fixture.times[:cls.training_count]
        cls.values = cls.fixture.observations[:cls.training_count]
        cls.future = cls.fixture.times[cls.training_count:cls.training_count + cls.horizon]
        cls.fits, cls.policies, cls.search = models.fit_families(cls.times, cls.values, SMALL_CONFIG)
        cls.replay = models.replay(cls.fixture.times, cls.fixture.observations, SMALL_CONFIG, cls.origins)

    def test_input_contract_excludes_source_labels_and_roles(self):
        self.assertEqual(set(inspect.signature(models.fit_families).parameters),
                         {"times", "observations", "config"})
        self.assertEqual(set(inspect.signature(models.replay).parameters),
                         {"times", "observations", "config", "origins"})

    def test_crossed_search_preserves_direct_cubic_lineages_and_one_common_pool(self):
        prefits = self.search["ratio_prefits"]
        self.assertEqual([row["pool_index"] for row in prefits], list(range(len(prefits))))
        admissible = set(models.RATIOS) - set(self.search["infeasible_ratios"])
        self.assertEqual({row["ratio"] for row in prefits}, admissible)
        frame = models.Frame(**self.search["frame"])
        inner_times = self.times[:self.search["inner_prefix_samples"]]
        for ratio in admissible:
            entries = [row for row in prefits if row["ratio"] == ratio]
            self.assertEqual(sum(row["lineage"] == "protected_quadratic" for row in entries), 1)
            self.assertTrue(any(row["lineage"].startswith("direct_cubic_") for row in entries))
            for row in entries:
                if row["lineage"] == "protected_quadratic":
                    a, b = row["quadratic_parameters"]
                    np.testing.assert_array_equal(row["cubic_parameters"], [a, (a + b) / 2, b])
                else:
                    expected = independent_cubic_projection(inner_times, np.asarray(row["cubic_parameters"]), frame)
                    np.testing.assert_allclose(row["quadratic_parameters"], expected, atol=4e-12, rtol=4e-12)
        expected_retained = set()
        shared_families = ("shared_2_0", "shared_2_1", "shared_3_0", "shared_3_1")
        for family in shared_families:
            ordered = sorted(prefits, key=lambda row: (row["crossed_inner_profile_scores"][family], row["pool_index"]))
            expected_retained.update(row["pool_index"] for row in ordered[:SMALL_CONFIG.shared_seed_budget])
        retained = self.search["retained_shared_pool_indices"]
        self.assertEqual(retained, sorted(expected_retained))
        expected_ratios = [prefits[index]["ratio"] for index in retained]
        for family in shared_families:
            fit = next(value for value in self.fits.values() if value.spec.family == family)
            self.assertEqual(self.search["inner_candidates_per_family"][family], len(retained))
            self.assertEqual([alias["candidate_index"] for alias in fit.aliases], list(range(len(retained))))
            self.assertEqual([alias["spec"]["ratio"] for alias in fit.aliases], expected_ratios)

    def test_inner_complexity_choice_is_reconstructable_and_zero_weight_is_raw_validation(self):
        split = self.training_count - 141
        expected_frame = models.Frame(float(self.times[0]), float(self.future[-1] - self.times[0]),
                                      float((self.times[0] + self.times[-1]) / 2),
                                      float((self.times[-1] - self.times[0]) / 2))
        for weight, mapping in self.policies.items():
            for family, fit_key in mapping.items():
                with self.subTest(weight=weight, family=family):
                    fit = self.fits[fit_key]
                    aliases = fit.aliases
                    self.assertIsNotNone(aliases)
                    selected = int(fit_key.split(":candidate")[1])
                    expected = min(aliases, key=lambda a: (
                        a["validation_loss"] + float(weight) * a["complexity"]["normalized_complexity"],
                        a["candidate_index"]))
                    self.assertEqual(selected, expected["candidate_index"])
                    self.assertEqual(fit.complexity, expected["complexity"])
                    self.assertEqual(fit.validation_loss, expected["validation_loss"])
                    self.assertEqual(fit.complexity["inner_sample_count"], split)
                    self.assertEqual(fit.frame, expected_frame)
                    record = fit.record(self.times, self.future, SMALL_CONFIG)
                    self.assertEqual(record["full_complexity"]["inner_sample_count"], self.training_count)
                    self.assertLessEqual(record["maximum_modeled_frequency"], SMALL_CONFIG.maximum_frequency + 1e-12)

    def test_channel_permutation_and_unit_scaling_preserve_fit_forecasts(self):
        permutation = [5, 2, 0, 4, 1, 3]
        gains = np.array([1e-13, 3.7, .02, 8e3, .3, 19.])
        transformed = transform_channels(self.fixture, permutation, gains.tolist())
        fits, mappings, _ = models.fit_families(transformed.times[:self.training_count],
                                               transformed.observations[:self.training_count], SMALL_CONFIG)
        self.assertEqual(mappings, self.policies)
        for key, original in self.fits.items():
            with self.subTest(fit=key):
                changed = fits[key]
                self.assertEqual(changed.spec, original.spec)
                self.assertAlmostEqual(changed.objective, original.objective, places=7)
                self.assertAlmostEqual(changed.validation_loss, original.validation_loss, places=6)
                np.testing.assert_allclose(changed.predict(self.future) / gains,
                                           original.predict(self.future)[:, permutation], atol=2e-6, rtol=2e-5)

    def test_same_observations_with_different_causal_labels_have_identical_replays(self):
        alternative = make_fixture("uncoupled_commensurate", seed=343, seconds=20.)
        np.testing.assert_array_equal(alternative.observations, self.fixture.observations)
        self.assertNotEqual(alternative.metadata["construction_label"], self.fixture.metadata["construction_label"])
        replay = models.replay(alternative.times, alternative.observations, SMALL_CONFIG, self.origins)
        self.assertEqual(replay, self.replay)

    def test_future_values_cannot_change_any_issued_forecast_policy_or_evidence(self):
        changed = self.fixture.observations.copy()
        changed[self.origins[1] + 1:] = np.random.default_rng(923).normal(size=changed[self.origins[1] + 1:].shape) + 4.
        replay = models.replay(self.fixture.times, changed, SMALL_CONFIG, self.origins)
        self.assertEqual(replay["records"][0], self.replay["records"][0])
        self.assertEqual(issued_fields(replay["records"][1]), issued_fields(self.replay["records"][1]))
        self.assertNotEqual(replay["records"][1]["fit_losses"], self.replay["records"][1]["fit_losses"])

    def test_appending_future_rows_cannot_change_existing_records(self):
        extended = make_fixture("shared_3_4", seed=343, seconds=32.)
        np.testing.assert_array_equal(extended.observations[:len(self.fixture.observations)], self.fixture.observations)
        replay = models.replay(extended.times, extended.observations, SMALL_CONFIG, self.origins)
        self.assertEqual(replay["records"], self.replay["records"])

    def test_historical_score_uses_matured_raw_loss_plus_recorded_cost(self):
        previous, current = self.replay["records"]
        for key, policy in current["policies"].items():
            weight = policy["complexity_weight"]
            for name, score in policy["historical_penalized_scores"].items():
                if name in ("mean", "ar", "trend"):
                    loss = previous["baseline_losses"][name]
                    cost = previous["baseline_complexities"][name]["normalized_complexity"]
                else:
                    old = previous["policies"][key]
                    loss = old["losses"][name]
                    cost = previous["fits"][old["family_fits"][name]]["full_complexity"]["normalized_complexity"]
                self.assertAlmostEqual(score, loss + weight * cost, places=13)
            expected = min(policy["historical_penalized_scores"], key=policy["historical_penalized_scores"].__getitem__)
            self.assertEqual(policy["selected"], expected)

    def test_zero_weight_results_do_not_depend_on_other_sensitivity_weights(self):
        config = replace(SMALL_CONFIG, complexity_weights=(0.,), primary_complexity_weight=0.)
        only_zero = models.replay(self.fixture.times, self.fixture.observations, config, self.origins)
        for original, replay in zip(self.replay["records"], only_zero["records"], strict=True):
            self.assertEqual(original["policies"]["0"], replay["policies"]["0"])
            for fit_key in replay["policies"]["0"]["family_fits"].values():
                self.assertEqual(original["fits"][fit_key], replay["fits"][fit_key])

    def test_overlapping_reversed_and_duplicate_origins_are_rejected(self):
        first = self.origins[0]
        for origins in ([first, first], [first, first + self.horizon - 1], [first + self.stride, first]):
            with self.subTest(origins=origins), self.assertRaisesRegex(
                    ValueError, "Origins must increase with disjoint forecast blocks"):
                models.replay(self.fixture.times, self.fixture.observations, SMALL_CONFIG, origins)

    def test_distinct_finite_weights_have_distinct_round_trip_keys(self):
        weights = (1., np.nextafter(1., np.inf), 1.0000001, 0., .25, 4.)
        keys = [models.weight_key(float(weight)) for weight in weights]
        self.assertEqual(len(set(keys)), len(weights))
        self.assertEqual([float(key) for key in keys], list(weights))


if __name__ == "__main__":
    unittest.main(verbosity=2)
