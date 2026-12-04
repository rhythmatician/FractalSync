#!/usr/bin/env python3
"""Construction checks for nonlinear timing and nuisance controls; no inference."""
from __future__ import annotations

import json
import math
import unittest

import numpy as np

from nonlinear_rhythm_fixtures import (
    AUXILIARY_FIXTURE_NAMES, EQUIVALENT_FIXTURES, FIXTURE_NAMES,
    PolynomialPhaseLaw, event_times, make_fixture, phase_kernel, smooth_change,
    transform_channels,
)


class NonlinearFixtureTests(unittest.TestCase):
    def test_menu_shapes_metadata_and_duration_prefix(self) -> None:
        self.assertEqual(len(FIXTURE_NAMES), 16)
        self.assertEqual(len(set(FIXTURE_NAMES)), 16)
        for seed in (0, 43):
            for name in FIXTURE_NAMES:
                with self.subTest(seed=seed, name=name):
                    full = make_fixture(name, seed=seed)
                    self.assertEqual(full.observations.shape, (2250, 6))
                    self.assertTrue(np.isfinite(full.observations).all())
                    json.dumps(full.metadata, allow_nan=False)
                    for duration in (10.7, 31.1):
                        prefix = make_fixture(name, seed=seed, seconds=duration)
                        n = prefix.times.size
                        np.testing.assert_array_equal(prefix.times, full.times[:n])
                        np.testing.assert_array_equal(prefix.observations, full.observations[:n])
                        for key in ("source_phase_turns", "source_rate_hz", "source_signals", "mixing", "noise"):
                            np.testing.assert_array_equal(prefix.truth[key], full.truth[key][:n])

    def test_equivalent_narrative_has_exact_observation_bytes(self) -> None:
        for seed in (0, 43):
            first, second = (make_fixture(name, seed=seed) for name in EQUIVALENT_FIXTURES)
            self.assertEqual(first.times.tobytes(), second.times.tobytes())
            self.assertEqual(first.observations.tobytes(), second.observations.tobytes())
            self.assertNotEqual(first.metadata["construction_label"], second.metadata["construction_label"])
            self.assertEqual(first.metadata["observational_equivalence_group"], second.metadata["observational_equivalence_group"])

    def test_phase_derivative_inverse_and_global_positive_bounds(self) -> None:
        laws = [PolynomialPhaseLaw(.8, .31, slope=.0075),
                PolynomialPhaseLaw(.8, .21, curvature=.0012),
                PolynomialPhaseLaw(3.68, .42, curvature=-.0024),
                PolynomialPhaseLaw(2.5, .72, slope=.01, curvature=.0004)]
        times = np.asarray([-8., 0., 5.1, 17.3, 24., 42.7, 48., 54.])
        for law in laws:
            lower, upper = law.bounds()
            self.assertGreater(lower, 0.)
            rate = law.rates(times)
            self.assertTrue(np.all((rate >= lower - 1e-14) & (rate <= upper + 1e-14)))
            np.testing.assert_allclose([law.phase_at(float(t)) for t in times], law.phase(times), atol=3e-14, rtol=0.)
            for t in times:
                self.assertAlmostEqual(law.invert(law.phase_at(float(t))), t, places=11)
            for t in (5.1, 17.3, 24., 42.7):
                eps = 1e-4
                derivative = (law.phase_at(t + eps) - law.phase_at(t - eps)) / (2 * eps)
                self.assertAlmostEqual(derivative, law.rate_at(t), places=8)
            short, _ = event_times(law, 17.)
            long, _ = event_times(law, 49.)
            np.testing.assert_array_equal(short, long[long < 17.])
        with self.assertRaises(ValueError):
            PolynomialPhaseLaw(.1, 0., slope=.1)

    def test_common_and_separate_timing_are_constructed_distinctly(self) -> None:
        for name in FIXTURE_NAMES:
            fixture = make_fixture(name, seed=43)
            if fixture.metadata["declared_relation_exact"]:
                phase = fixture.truth["source_phase_turns"]
                offsets = fixture.truth["source_phase_offsets"]
                common = fixture.truth["reference_common_phase_turns"]
                for source, order in enumerate((3, 4)):
                    np.testing.assert_allclose((phase[:, source] - offsets[source]) / order, common, atol=3e-14, rtol=0.)
                    np.testing.assert_allclose(fixture.truth["source_rate_hz"][:, source] / order,
                                               fixture.truth["reference_common_rate_hz"], atol=5e-16, rtol=0.)
        independent = make_fixture("separate_cubic_phase")
        rates = independent.truth["source_rate_hz"]
        self.assertGreater(float(np.ptp(rates[:, 1] / rates[:, 0])), .6)
        for name, ratio in (("detuned_1pct_phase", (4 / 3) * 1.01), ("detuned_8pct_phase", (4 / 3) * 1.08)):
            rates = make_fixture(name).truth["source_rate_hz"]
            np.testing.assert_allclose(rates[:, 1] / rates[:, 0], ratio, rtol=1e-15, atol=0.)

    def test_phase_kernel_matches_independent_causal_sum(self) -> None:
        phases = np.asarray([-.9, -.1, 0., .17, .51, .999, 1.17, 3.51])
        for tau, tail in ((.156, .18), (.288, .18), (.312, .36)):
            actual = phase_kernel(phases, tau, tail)
            age = np.remainder(phases, 1.)
            expected = np.zeros(phases.size)
            for past_cycle in range(100):
                lag = age + past_cycle
                expected += (1 - tail) * np.exp(-lag / tau) + tail * np.exp(-lag / (3 * tau))
            np.testing.assert_allclose(actual, expected, atol=3e-15, rtol=2e-15)
            self.assertTrue(np.all(actual > 0.))
            np.testing.assert_allclose(phase_kernel(phases + 3, tau, tail), actual, atol=3e-15, rtol=2e-15)

    def test_stationary_kernel_equivalence_and_tempo_shape_difference(self) -> None:
        self.assertTrue(set(AUXILIARY_FIXTURE_NAMES).isdisjoint(FIXTURE_NAMES))
        phase, physical = (make_fixture(name, seed=43) for name in AUXILIARY_FIXTURE_NAMES)
        np.testing.assert_allclose(phase.truth["source_signals"], physical.truth["source_signals"], atol=2e-6, rtol=0.)
        np.testing.assert_array_equal(phase.truth["noise"], physical.truth["noise"])
        cubic_phase = make_fixture("common_cubic_phase", seed=43)
        cubic_physical = make_fixture("common_cubic_physical", seed=43)
        np.testing.assert_array_equal(cubic_phase.truth["source_phase_turns"], cubic_physical.truth["source_phase_turns"])
        self.assertGreater(float(np.mean(np.abs(cubic_phase.truth["source_signals"] - cubic_physical.truth["source_signals"]))), .02)

    def test_shape_and_mixing_changes_leave_timing_unchanged(self) -> None:
        for coordinate in ("phase", "physical"):
            original = make_fixture(f"common_cubic_{coordinate}")
            shape = make_fixture(f"common_cubic_{coordinate}_shape_change")
            mixing = make_fixture(f"common_cubic_{coordinate}_mixing_change")
            before = original.times < 16.
            after = original.times > 32.
            for changed in (shape, mixing):
                np.testing.assert_array_equal(changed.truth["source_phase_turns"], original.truth["source_phase_turns"])
                np.testing.assert_array_equal(changed.truth["source_rate_hz"], original.truth["source_rate_hz"])
                np.testing.assert_array_equal(changed.truth["noise"], original.truth["noise"])
                np.testing.assert_array_equal(changed.observations[before], original.observations[before])
                self.assertGreater(float(np.max(np.abs(changed.observations[after] - original.observations[after]))), .05)
            np.testing.assert_array_equal(shape.truth["mixing"], original.truth["mixing"])
            np.testing.assert_array_equal(mixing.truth["source_signals"], original.truth["source_signals"])
        sample = smooth_change(np.asarray([0., 16., 24., 32., 48.]))
        np.testing.assert_allclose(sample, [0., 0., .5, 1., 1.], atol=1e-15)

    def test_fourier_mechanics_controls_are_positive_and_within_four_harmonics(self) -> None:
        for name in ("common_quadratic_fourier", "common_cubic_fourier"):
            fixture = make_fixture(name, seed=43)
            phase = fixture.truth["source_phase_turns"]
            columns = [np.ones(fixture.times.size)]
            for source in range(2):
                for harmonic in range(1, 5):
                    angle = 2 * math.pi * harmonic * phase[:, source]
                    columns.extend((np.cos(angle), np.sin(angle)))
            design = np.column_stack(columns)
            target = fixture.truth["noiseless_observations"]
            coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
            self.assertLess(float(np.max(np.abs(design @ coefficients - target))), 5e-12)
            self.assertGreater(float(np.min(fixture.truth["source_signals"])), .1)
            self.assertTrue(fixture.metadata["fourier_mechanics_control"])
            self.assertLess(fixture.metadata["maximum_fourier_frequency_hz"], 20.)

    def test_noise_only_and_channel_transform_reconstruction(self) -> None:
        noise = make_fixture("colored_noise")
        np.testing.assert_array_equal(noise.truth["source_present"], [0., 0.])
        np.testing.assert_array_equal(noise.truth["source_signals"], np.zeros((2250, 2)))
        np.testing.assert_array_equal(noise.observations, noise.truth["noise"] + noise.truth["baseline"])
        original = make_fixture("common_cubic_phase_mixing_change")
        permutation = [5, 2, 0, 4, 1, 3]
        scales = [2., .3, 1.2, 4., .7, .5]
        changed = transform_channels(original, permutation, scales)
        inverse = np.argsort(permutation)
        restored = (changed.observations / np.asarray(scales))[..., inverse]
        np.testing.assert_allclose(restored, original.observations, atol=5e-16, rtol=5e-16)
        signal = np.sum(changed.truth["mixing"] * changed.truth["source_signals"][:, None, :], axis=2)
        np.testing.assert_allclose(signal + changed.truth["noise"] + changed.truth["baseline"], changed.observations, atol=1e-15, rtol=5e-16)

    def test_invalid_inputs(self) -> None:
        for name, seed, seconds, dt in (("absent", 43, 48., .02), (FIXTURE_NAMES[0], -1, 48., .02),
                                         (FIXTURE_NAMES[0], 0, 0., .02), (FIXTURE_NAMES[0], 0, 48., float("nan"))):
            with self.assertRaises(ValueError):
                make_fixture(name, seed=seed, seconds=seconds, dt=dt)
        for tau, tail in ((0., .5), (.2, 1.1), (float("inf"), .5)):
            with self.assertRaises(ValueError):
                phase_kernel(np.asarray([.5]), tau, tail)


if __name__ == "__main__":
    unittest.main(verbosity=2)
