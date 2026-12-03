"""Numerical checks for offline alignment mechanics, not correspondence truth."""
import unittest

import numpy as np
from scipy.optimize import minimize_scalar
from verify_schism_bridge_repetitions import SAMPLES_PER_EIGHTH, eval_pred, score

from align_schism_reference import affine_fit, monotone_path, normalized
from check_schism_onset_correspondence import affine_scores
from build_schism_evaluation_reference import rate_peaks


def scalar_objective(cost, penalty, free_tail):
    n, m = cost.shape
    table = np.full((n + 1, m + 1), np.inf)
    table[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            table[i, j] = float(cost[i - 1, j - 1]) + min(
                table[i - 1, j - 1], table[i - 1, j] + penalty,
                table[i, j - 1] + penalty)
    first_end = max(1, m - free_tail)
    endpoints = np.arange(first_end, m + 1)
    end = int(endpoints[np.argmin(table[n, endpoints] + 0.15 * (m - endpoints))])
    return table[n, end], end - 1


def reconstructed_objective(cost, penalty, path):
    steps = np.diff(path, axis=0)
    if not np.all(np.isin(steps, [0, 1])) or np.any(np.sum(steps, axis=1) == 0):
        raise AssertionError("invalid DTW path step")
    return float(cost[path[:, 0], path[:, 1]].sum(dtype=np.float64) +
                 penalty * np.sum(np.any(steps == 0, axis=1)))


class AlignmentMechanicsChecks(unittest.TestCase):
    def test_vector_recurrence_and_path_match_scalar(self):
        rng = np.random.default_rng(343)
        for dtype in (np.float32, np.float64):
            for shape in ((1, 1), (1, 13), (9, 1), (13, 17), (20, 4000)):
                cost = rng.random(shape).astype(dtype)
                path, value = monotone_path(cost, 0.18, 0)
                scalar, end = scalar_objective(cost, 0.18, 0)
                self.assertAlmostEqual(value, scalar, places=8)
                self.assertAlmostEqual(value, reconstructed_objective(cost, 0.18, path), places=8)
                self.assertEqual(tuple(path[0]), (0, 0))
                self.assertEqual(tuple(path[-1]), (shape[0] - 1, end))

    def test_free_endpoint_is_selected_using_declared_tail_charge(self):
        rng = np.random.default_rng(19)
        for free in (0, 1, 4, 40):
            cost = rng.random((11, 19))
            path, value = monotone_path(cost, 0.23, free)
            scalar, end = scalar_objective(cost, 0.23, free)
            self.assertEqual(int(path[-1, 1]), end)
            self.assertAlmostEqual(value, scalar, places=10)
            self.assertAlmostEqual(value, reconstructed_objective(cost, 0.23, path), places=10)

    def test_known_diagonal_and_unused_tail(self):
        cost = np.ones((8, 12))
        cost[np.arange(8), np.arange(8)] = 0
        path, value = monotone_path(cost, 0.18, 4)
        np.testing.assert_array_equal(path, np.c_[np.arange(8), np.arange(8)])
        self.assertAlmostEqual(value, 0)
        fixed_path, fixed_value = monotone_path(cost, 0.18, 0)
        self.assertEqual(tuple(fixed_path[-1]), (7, 11))
        self.assertGreater(fixed_value, value)

    def test_normalization_keeps_silence_finite(self):
        values = normalized(np.array([[0., 0.], [3., 4.]]))
        np.testing.assert_allclose(values, [[0, 0], [.6, .8]])

    def test_exact_affine_transform_is_recovered(self):
        x = np.linspace(300, 320, 201)
        fit = affine_fit(x, 1.013 * x + 2.8)
        self.assertAlmostEqual(fit["slope"], 1.013, places=10)
        self.assertAlmostEqual(fit["audio_center"], 1.013 * x.mean() + 2.8, places=10)
        self.assertLess(fit["residual_p95_abs_seconds"], 1e-10)

    def test_irregular_onsets_recover_offset_and_scale(self):
        events = np.array([0.0, .21, .61, 1.13, 1.39, 2.02, 2.77])
        times = np.arange(0, 5, .002)
        truth = 1.21 + .97*events
        evidence = np.exp(-.5*((times[:, None]-truth[None, :])/.008)**2).sum(axis=1)
        starts, slopes = np.arange(1.15, 1.271, .01), np.arange(.94, 1.001, .01)
        scores = affine_scores(events, np.ones(len(events))/len(events), times, evidence, starts, slopes)
        i, j = np.unravel_index(np.argmax(scores), scores.shape)
        self.assertAlmostEqual(starts[j], 1.21)
        self.assertAlmostEqual(slopes[i], .97)

    def test_spectral_harmonic_scale_and_boundary_are_explicit(self):
        times = np.arange(0, 12, .01)
        values = np.sin(2*np.pi*6*1.87*times)
        row, _, _ = rate_peaks(values, 100, 6)
        self.assertLess(abs(row["quarter_rate_hz"]-1.87), .001)
        self.assertFalse(row["at_search_boundary"])
        # A wrong supplied harmonic scale must not masquerade as the same rate.
        wrong, _, _ = rate_peaks(values, 100, 2)
        self.assertEqual(wrong["harmonic_order_supplied"], 2)
        self.assertLess(wrong["peak_power"], row["peak_power"]*.001)


class BridgeTemplateMechanicsChecks(unittest.TestCase):
    def test_half_open_support_and_normalized_linear_interpolation(self):
        template = np.zeros((2, 12))
        template[0, :3] = np.array([1., -1., 0.]) / np.sqrt(2)
        template[1, :3] = np.array([0., 1., -1.]) / np.sqrt(2)
        time = np.array([-0.01, 0., 0.5 / SAMPLES_PER_EIGHTH,
                         1. / SAMPLES_PER_EIGHTH, 1.])
        predicted = eval_pred(time, 0., 1., template)
        np.testing.assert_array_equal(predicted[[0, 3, 4]], np.zeros((3, 12)))
        np.testing.assert_allclose(predicted[1], template[0], atol=1e-15)
        expected_midpoint = np.zeros(12)
        expected_midpoint[:3] = np.array([1., 0., -1.]) / np.sqrt(2)
        np.testing.assert_allclose(predicted[2], expected_midpoint, atol=1e-15)
        with self.assertRaises(ValueError):
            eval_pred(time, 0., 0., template)

    def test_rate_recovery_against_analytic_periodic_observations(self):
        # Analytic observations are not generated with eval_pred. The template
        # is only a finite-grid approximation to this known continuous curve.
        first = np.zeros(12)
        second = np.zeros(12)
        first[:3] = np.array([1., -1., 0.]) / np.sqrt(2)
        second[:3] = np.array([1., 1., -2.]) / np.sqrt(6)
        units = np.arange(12 * SAMPLES_PER_EIGHTH + 1) / SAMPLES_PER_EIGHTH
        template = np.cos(2 * np.pi * units[:, None]) * first + np.sin(
            2 * np.pi * units[:, None]
        ) * second
        known_start = 0.17
        known_eighth = 0.30
        time = np.linspace(0.3, 3.1, 311)
        phase = 2 * np.pi * (time - known_start) / known_eighth
        observed = np.cos(phase[:, None]) * first + np.sin(phase[:, None]) * second
        result = minimize_scalar(
            lambda eighth: score(np.array([known_start, eighth]), time, observed, template),
            bounds=(0.28, 0.32), method="bounded", options={"xatol": 1e-12},
        )
        self.assertTrue(result.success)
        self.assertAlmostEqual(result.x, known_eighth, places=6)
        self.assertLess(result.fun, 1e-8)



if __name__ == "__main__":
    unittest.main()
