"""Numerical and causality checks for the offline mixed-channel comparator.

These check mechanics and observational invariances. They do not require a
particular winning causal interpretation for any musical or synthetic source.
"""
from __future__ import annotations

import copy
from dataclasses import replace
import inspect
import unittest
from unittest.mock import patch

import numpy as np

import mixed_rhythm_models as models
from mixed_rhythm_fixtures import make_fixture, transform_channels


SMALL_CONFIG = models.ModelConfig(
    seed_budget=3, refine_budget=1, template_harmonics=(14,), optimizer_iterations=40,
    minimum_history_blocks=1, history_blocks=3,
)
NATIVE_DT = 1024 / 48000


def issued_fields(record: dict) -> dict:
    """Strip only quantities that are explicitly scored after the forecast."""
    result = copy.deepcopy(record)
    del result["losses"]
    del result["selected_loss"]
    for fit in result["fits"].values():
        fit.pop("future_ablation_losses", None)
    return result


def fixed_fit(
    spec: models.WaveSpec, parameters: np.ndarray,
    time: np.ndarray, values: np.ndarray, config: models.ModelConfig,
) -> models.WaveFit:
    objective, coefficients, _, _ = models.profile(time, values, spec, parameters, config)
    return models.WaveFit(
        spec=spec, parameters=parameters, coefficients=coefficients, center=0.,
        mean=np.zeros(values.shape[1]), scale=np.ones(values.shape[1]),
        objective=objective, validation_loss=0., rank=0, condition=0.,
        converged=True, alias_losses=[],
    )


class ProfileMechanicsChecks(unittest.TestCase):
    def test_profile_matches_augmented_ridge_least_squares_and_finite_differences(self):
        rng = np.random.default_rng(343)
        time = np.linspace(-3.7, 2.9, 187)
        values = rng.normal(size=(len(time), 3))
        values[:, 0] += np.sin(2 * np.pi * .83 * time)
        config = replace(SMALL_CONFIG, ridge_per_sample=.04)
        cases = (
            (models.WaveSpec("pulse", ((1, 2),)), np.array([.91, .011])),
            (models.WaveSpec("periodic", ((1, 2, 3, 4, 5),)), np.array([.41, -.009])),
            (models.WaveSpec("shared_pair", ((3, 4, 6, 8),), (3, 4)), np.array([.71, .014])),
            (models.WaveSpec("two_phase", ((1, 2), (1, 2))),
             np.array([.91, .011, 1.47, -.014])),
        )
        for spec, parameters in cases:
            with self.subTest(family=spec.family):
                objective, coefficients, _, gradient = models.profile(
                    time, values, spec, parameters, config,
                )
                matrix, _ = models.design(time, spec, parameters)
                penalty = np.sqrt(config.ridge_per_sample * len(time)) * np.eye(matrix.shape[1])
                penalty[0, 0] = 0.
                augmented = np.vstack((matrix, penalty))
                target = np.vstack((values, np.zeros((matrix.shape[1], values.shape[1]))))
                direct, *_ = np.linalg.lstsq(augmented, target, rcond=None)
                np.testing.assert_allclose(coefficients, direct, rtol=2e-11, atol=2e-12)
                expected_loss = np.sum((target - augmented @ direct) ** 2) / values.size
                self.assertAlmostEqual(objective, expected_loss, places=12)
                finite_difference = []
                for index in range(len(parameters)):
                    step = 1e-6 if index % 2 == 0 else 1e-7
                    plus, minus = parameters.copy(), parameters.copy()
                    plus[index] += step
                    minus[index] -= step
                    upper = models.profile(time, values, spec, plus, config)[0]
                    lower = models.profile(time, values, spec, minus, config)[0]
                    finite_difference.append((upper - lower) / (2 * step))
                np.testing.assert_allclose(gradient, finite_difference, rtol=2e-5, atol=3e-7)

    def test_recenter_is_a_phase_gauge_with_ridge_and_future_prediction(self):
        rng = np.random.default_rng(35)
        time = np.linspace(-6., 6., 321)
        future = np.linspace(6.02, 7.1, 41)
        spec = models.WaveSpec("two_phase", ((1, 2, 3), (1, 2)))
        parameters = np.array([.8, .012, 1.37, -.017])
        values = np.column_stack((
            np.sin(2 * np.pi * .92 * time),
            np.cos(2 * np.pi * 1.53 * time),
        )) + .15 * rng.normal(size=(len(time), 2))
        config = replace(SMALL_CONFIG, ridge_per_sample=.02)
        elapsed = 2.3
        shifted = models.recenter(parameters, elapsed)
        loss, coefficients, _, _ = models.profile(time, values, spec, parameters, config)
        shifted_loss, shifted_coefficients, _, _ = models.profile(
            time - elapsed, values, spec, shifted, config,
        )
        # Independently rotate each cosine/sine pair by the absorbed constant.
        rotated = coefficients.copy()
        offset = 1
        for group, orders in enumerate(spec.orders):
            rate, chirp = parameters[2 * group:2 * group + 2]
            constant = rate * (elapsed + .5 * chirp * elapsed ** 2)
            for harmonic in orders:
                angle = 2 * np.pi * harmonic * constant
                cosine, sine = coefficients[offset:offset + 2]
                rotated[offset] = cosine * np.cos(angle) + sine * np.sin(angle)
                rotated[offset + 1] = -cosine * np.sin(angle) + sine * np.cos(angle)
                offset += 2
        self.assertAlmostEqual(loss, shifted_loss, places=12)
        np.testing.assert_allclose(shifted_coefficients, rotated, atol=3e-12, rtol=3e-11)
        original_future, _ = models.design(future, spec, parameters)
        shifted_future, _ = models.design(future - elapsed, spec, shifted)
        np.testing.assert_allclose(
            original_future @ coefficients, shifted_future @ shifted_coefficients,
            atol=3e-12, rtol=3e-11,
        )

    def test_shared_harmonic_survives_both_unique_family_ablations(self):
        time = np.linspace(-6., 6., 601)
        future = np.linspace(6.02, 7., 50)
        spec = models.WaveSpec("shared_pair", ((1, 2, 4),), (1, 2))
        parameters = np.array([.8, .008])
        phase = .8 * (time + .5 * .008 * time ** 2)
        values = np.column_stack((np.cos(4 * np.pi * phase), np.sin(4 * np.pi * phase)))
        config = replace(SMALL_CONFIG, ridge_per_sample=0.)
        fit = fixed_fit(spec, parameters, time, values, config)
        predictions, ranks = models.unique_family_ablation(fit, time, values, future, config)
        self.assertEqual(ranks, [2, 2])
        for prediction in predictions:
            np.testing.assert_allclose(prediction, fit.predict(future), atol=2e-11)

    def test_crossing_chirps_have_conditional_rank_even_at_equal_center_rates(self):
        time = np.linspace(-6., 6., 601)
        future = np.linspace(6.02, 7., 50)
        spec = models.WaveSpec("two_phase", ((1, 2), (1, 2)))
        parameters = np.array([2., .025, 2., -.025])
        values = np.column_stack((
            np.sin(2 * np.pi * (2 * time + .025 * time ** 2)),
            np.cos(2 * np.pi * (2 * time - .025 * time ** 2)),
        ))
        fit = fixed_fit(spec, parameters, time, values, SMALL_CONFIG)
        _, ranks = models.unique_family_ablation(fit, time, values, future, SMALL_CONFIG)
        self.assertEqual(ranks, [4, 4])
        coincident = fixed_fit(spec, np.array([2., .025, 2., .025]), time, values, SMALL_CONFIG)
        _, coincident_ranks = models.unique_family_ablation(
            coincident, time, values, future, SMALL_CONFIG,
        )
        self.assertEqual(coincident_ranks, [0, 0])

    def test_scaling_preserves_very_small_units_and_constant_channels(self):
        time = np.linspace(0., 5., 211)
        values = np.column_stack((
            .3 + np.sin(2 * np.pi * .8 * time),
            3. + .7 * np.cos(2 * np.pi * 1.3 * time),
            np.full(len(time), 7.), np.zeros(len(time)),
        ))
        normalized, mean, scale = models.scale_training(values)
        gains = np.array([1e-200, 1e200, 1e-150, 1e150])
        changed, changed_mean, changed_scale = models.scale_training(values * gains)
        np.testing.assert_allclose(changed, normalized, rtol=2e-14, atol=2e-14)
        np.testing.assert_allclose(changed_mean / gains, mean, rtol=2e-14, atol=2e-14)
        np.testing.assert_allclose(changed_scale[:2] / gains[:2], scale[:2], rtol=2e-14)
        np.testing.assert_array_equal(normalized[:, 2:], np.zeros((len(time), 2)))
        self.assertTrue(np.isfinite(changed).all())

    def test_ar_one_step_fit_and_multistep_closed_form(self):
        time = np.arange(120)
        first = 3. + 1.2 * .94 ** time + .03 * np.sin(.13 * time)
        values = np.column_stack((first, 7. * first - 2.))
        forecast = models.ar_forecast(values, horizon=16, order=1)
        expected = np.empty_like(forecast)
        # Closed-form ridge AR(1) in raw units, with a free intercept. This
        # avoids using the implementation's lag matrix or recursive loop.
        for channel in range(values.shape[1]):
            observed = values[:, channel]
            lagged, target = observed[:-1], observed[1:]
            penalty = .01 * len(lagged) * np.var(observed)
            rate = np.sum((lagged - lagged.mean()) * (target - target.mean())) / (
                np.sum((lagged - lagged.mean()) ** 2) + penalty
            )
            intercept = target.mean() - rate * lagged.mean()
            fixed_point = intercept / (1 - rate)
            expected[:, channel] = fixed_point + rate ** np.arange(1, 17) * (
                observed[-1] - fixed_point
            )
        np.testing.assert_allclose(forecast, expected, atol=3e-12, rtol=3e-12)
        np.testing.assert_array_equal(forecast[:7], models.ar_forecast(values, horizon=7, order=1))

    def test_predictive_state_requires_each_extra_family_and_matured_evidence(self):
        config = replace(SMALL_CONFIG, minimum_history_blocks=3)
        losses = {"mean": 1., "ar": .9, "pulse": .75, "periodic": .6,
                  "shared_pair": .65, "two_phase": .4}
        record = {"losses": losses, "fits": {
            "two_phase": {"future_ablation_losses": [.7, .7]},
        }}
        history = [copy.deepcopy(record) for _ in range(3)]
        current_fits = {family: {"observed_base_cycles": [4.]}
                        for family in models.FAMILIES}
        current_fits["two_phase"]["conditional_rank_per_family"] = [4, 4]
        self.assertEqual(models.predictive_state(history[:2], current_fits, config)["outcome"],
                         "warming")
        supported = models.predictive_state(history, current_fits, config)
        self.assertEqual(supported["outcome"], "additional_phase_forecast_gain")
        self.assertEqual(supported["required_consistent_blocks"], 2)
        # Even a strong joint forecast cannot establish a second contribution
        # when removing one family makes no difference on held-out blocks.
        weak_family = copy.deepcopy(history)
        for previous in weak_family:
            previous["fits"]["two_phase"]["future_ablation_losses"][1] = .4
        self.assertEqual(models.predictive_state(weak_family, current_fits, config)["outcome"],
                         "one_phase_forecast_gain")
        duplicate_basis = copy.deepcopy(current_fits)
        duplicate_basis["two_phase"]["conditional_rank_per_family"] = [4, 0]
        self.assertEqual(models.predictive_state(history, duplicate_basis, config)["outcome"],
                         "one_phase_forecast_gain")
        # Current coefficients/ranks are available before issuing a forecast;
        # a fabricated current future score must not influence that decision.
        for impossible_future_loss in (0., 1e12):
            contaminated = copy.deepcopy(current_fits)
            contaminated["two_phase"]["future_ablation_losses"] = [impossible_future_loss] * 2
            contaminated["two_phase"]["losses"] = {"two_phase": impossible_future_loss}
            self.assertEqual(models.predictive_state(history, contaminated, config), supported)

    def test_perfect_baselines_cannot_establish_relative_forecast_gain(self):
        config = replace(SMALL_CONFIG, minimum_history_blocks=3)
        previous = {
            "losses": {name: 0. for name in ("mean", "ar", *models.FAMILIES)},
            "fits": {"two_phase": {"future_ablation_losses": [0., 0.]}},
        }
        history = [copy.deepcopy(previous) for _ in range(3)]
        fits = {family: {"observed_base_cycles": [4.]}
                for family in models.FAMILIES}
        fits["two_phase"]["conditional_rank_per_family"] = [4, 4]
        state = models.predictive_state(history, fits, config)
        self.assertEqual(state["outcome"], "unresolved")

    def test_predictive_state_is_invariant_to_independent_family_label_swaps(self):
        config = replace(SMALL_CONFIG, minimum_history_blocks=3)
        losses = {"mean": 1., "ar": .9, "pulse": .75, "periodic": .6,
                  "shared_pair": .65, "two_phase": .4}
        previous = {"losses": losses, "fits": {
            "two_phase": {"future_ablation_losses": [10.4, .4]},
        }}
        history = [copy.deepcopy(previous) for _ in range(3)]
        swapped = copy.deepcopy(history)
        swapped[1]["fits"]["two_phase"]["future_ablation_losses"].reverse()
        fits = {family: {"observed_base_cycles": [4.]}
                for family in models.FAMILIES}
        fits["two_phase"]["conditional_rank_per_family"] = [4, 4]
        first = models.predictive_state(history, fits, config)
        second = models.predictive_state(swapped, fits, config)
        self.assertEqual(first["outcome"], "one_phase_forecast_gain")
        self.assertEqual(second["outcome"], first["outcome"])


class FittedModelChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = make_fixture("shared_3_4", seed=343, seconds=20.)
        cls.train = round(SMALL_CONFIG.train_seconds / NATIVE_DT)
        cls.horizon = round(SMALL_CONFIG.horizon_seconds / NATIVE_DT)
        cls.stride = round(SMALL_CONFIG.stride_seconds / NATIVE_DT)
        cls.train_times = cls.fixture.times[:cls.train]
        cls.train_values = cls.fixture.observations[:cls.train]
        cls.future_times = cls.fixture.times[cls.train:cls.train + cls.horizon]
        cls.fits = models.fit_families(cls.train_times, cls.train_values, SMALL_CONFIG)

    def test_shared_aliases_deduplicate_overlapping_harmonics(self):
        aliases = self.fits["shared_pair"].alias_losses
        overlap_case = [alias for alias in aliases if alias["ratio"] == (1, 2)]
        self.assertTrue(overlap_case)
        for alias in overlap_case:
            self.assertEqual(alias["orders"], ((1, 2, 4),))
            matrix, _ = models.design(
                np.linspace(-6., 6., 601), models.WaveSpec("shared_pair", alias["orders"], (1, 2)),
                np.array([.83, .012]),
            )
            self.assertEqual(matrix.shape[1], 7)
            self.assertEqual(np.linalg.matrix_rank(matrix), 7)
        for alias in aliases:
            orders = alias["orders"][0]
            self.assertEqual(len(orders), len(set(orders)))

    def test_bandlimit_covers_actual_quantized_train_and_forecast_extent(self):
        self.assertEqual(self.horizon, 47)
        self.assertGreater(self.future_times[-1] - self.train_times[-1], 1.)
        # Observe the optimizer's bounds while independently evaluating the
        # extremal frequencies at every actual train/forecast timestamp.
        split = len(self.train_times) - round(SMALL_CONFIG.validation_seconds / NATIVE_DT)
        inner_center = (self.train_times[0] + self.train_times[split - 1]) / 2
        full_center = (self.train_times[0] + self.train_times[-1]) / 2
        centers = (inner_center, full_center)
        expected_extents = [max(abs(self.train_times[0] - center), self.future_times[-1] - center)
                            for center in centers]
        recorded = []
        original = models.bounds_for

        def checked(spec, extent, config):
            bounds = original(spec, extent, config)
            index = int(np.argmin(np.abs(np.asarray(expected_extents) - extent)))
            self.assertAlmostEqual(extent, expected_extents[index], places=10)
            full_times = np.concatenate((self.train_times, self.future_times)) - centers[index]
            for group, orders in enumerate(spec.orders):
                maximum_rate = bounds[2 * group][1]
                for chirp in bounds[2 * group + 1]:
                    rates = maximum_rate * (1 + chirp * full_times)
                    self.assertGreater(float(rates.min()), 0.)
                    self.assertLessEqual(float(np.max(np.abs(rates))) * max(orders),
                                         config.maximum_frequency + 1e-10)
            recorded.append(spec.family)
            return bounds

        with patch.object(models, "bounds_for", side_effect=checked):
            fits = models.fit_families(self.train_times, self.train_values, SMALL_CONFIG)
        self.assertEqual(set(recorded), set(models.FAMILIES))
        for fit in fits.values():
            details = fit.record(self.train_times, self.future_times)
            self.assertLessEqual(details["maximum_modeled_frequency"], 20. + 1e-10)
        with self.assertRaises(ValueError):
            models.bounds_for(models.WaveSpec("pulse", ((1, 2),)), 40., SMALL_CONFIG)

    def test_channel_permutation_and_positive_unit_scaling_preserve_fits(self):
        permutation = [5, 2, 0, 4, 1, 3]
        gains = [1e-13, 3.7, .02, 8e3, .3, 19.]
        transformed = transform_channels(self.fixture, permutation, gains)
        fits = models.fit_families(
            transformed.times[:self.train], transformed.observations[:self.train], SMALL_CONFIG,
        )
        normalized, _, _ = models.scale_training(self.train_values)
        transformed_normalized, _, _ = models.scale_training(transformed.observations[:self.train])
        np.testing.assert_allclose(transformed_normalized, normalized[:, permutation], atol=2e-14)
        for name, original in self.fits.items():
            with self.subTest(family=name):
                changed = fits[name]
                self.assertEqual(changed.spec, original.spec)
                self.assertAlmostEqual(changed.objective, original.objective, places=7)
                self.assertAlmostEqual(changed.validation_loss, original.validation_loss, places=6)
                np.testing.assert_allclose(
                    changed.predict(self.future_times) / np.asarray(gains),
                    original.predict(self.future_times)[:, permutation],
                    atol=2e-6, rtol=2e-5,
                )

    def test_input_contract_has_no_labels_or_roles(self):
        self.assertEqual(set(inspect.signature(models.fit_families).parameters),
                         {"times", "observations", "config"})
        self.assertEqual(set(inspect.signature(models.replay).parameters),
                         {"times", "observations", "config", "origins"})

    def test_identical_observations_under_different_causal_labels_give_identical_results(self):
        alternative = make_fixture("uncoupled_commensurate", seed=343, seconds=20.)
        np.testing.assert_array_equal(alternative.observations, self.fixture.observations)
        self.assertNotEqual(alternative.metadata["construction_label"],
                            self.fixture.metadata["construction_label"])
        # Use one tick beyond the nominal first legal origin: 12 s / native_dt
        # is exactly a half integer, sensitive to timestamp subtraction roundoff.
        origins = [self.train]
        expected = models.replay(self.fixture.times, self.fixture.observations, SMALL_CONFIG, origins)
        actual = models.replay(alternative.times, alternative.observations, SMALL_CONFIG, origins)
        self.assertEqual(expected, actual)

    def test_outer_prefix_invariance_under_changed_future(self):
        origins = [self.train + index * self.stride for index in range(3)]
        altered = self.fixture.observations.copy()
        boundary = origins[1] + 1
        rng = np.random.default_rng(923)
        altered[boundary:] = 4. + rng.normal(size=altered[boundary:].shape)
        original = models.replay(self.fixture.times, self.fixture.observations, SMALL_CONFIG, origins)
        changed = models.replay(self.fixture.times, altered, SMALL_CONFIG, origins)
        self.assertEqual(original["records"][0], changed["records"][0])
        self.assertEqual(issued_fields(original["records"][1]), issued_fields(changed["records"][1]))
        self.assertNotEqual(original["records"][1]["losses"], changed["records"][1]["losses"])
        self.assertEqual(original["records"][1]["selection_used_matured_blocks"], 1)
        self.assertEqual(original["records"][1]["selected"], changed["records"][1]["selected"])

    def test_appending_future_rows_does_not_change_issued_forecast(self):
        extended = make_fixture("shared_3_4", seed=343, seconds=32.)
        np.testing.assert_array_equal(extended.times[:len(self.fixture.times)], self.fixture.times)
        np.testing.assert_array_equal(
            extended.observations[:len(self.fixture.observations)], self.fixture.observations,
        )
        origins = [self.train + 20]
        prefix = models.replay(self.fixture.times, self.fixture.observations, SMALL_CONFIG, origins)
        complete = models.replay(extended.times, extended.observations, SMALL_CONFIG, origins)
        self.assertEqual(prefix["records"], complete["records"])

    def test_explicit_origins_cannot_read_unmatured_or_reverse_losses(self):
        first = self.train
        for origins in ([first, first], [first, first + self.horizon - 1],
                        [first + self.stride, first]):
            with self.subTest(origins=origins), self.assertRaisesRegex(
                ValueError, "Origins must increase with disjoint matured forecast blocks",
            ):
                models.replay(self.fixture.times, self.fixture.observations, SMALL_CONFIG, origins)


if __name__ == "__main__":
    unittest.main(verbosity=2)
