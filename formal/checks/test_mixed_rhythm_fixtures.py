#!/usr/bin/env python3
"""Construction/identifiability checks; no estimator performance assertions."""
from __future__ import annotations

import json
import unittest

import numpy as np

from mixed_rhythm_fixtures import (
    FIXTURE_NAMES, PhaseLaw, causal_pulse_signal, make_fixture, transform_channels,
)


class FixtureTests(unittest.TestCase):
    def test_exact_duration_prefixes_across_changes_and_noise(self) -> None:
        for name in FIXTURE_NAMES:
            for seed in [0, 17]:
                full = make_fixture(name, seed=seed, seconds=48.0)
                self.assertEqual(full.observations.shape, (2250, 6))
                self.assertTrue(np.isfinite(full.observations).all())
                self.assertTrue((full.truth["source_signals"] >= 0).all())
                json.dumps(full.metadata, allow_nan=False)
                for seconds in [12.7, 31.1]:
                    short = make_fixture(name, seed=seed, seconds=seconds)
                    size = len(short.times)
                    self.assertTrue(np.array_equal(short.times, full.times[:size]), name)
                    self.assertTrue(np.array_equal(short.observations, full.observations[:size]),
                                    (name, seed, seconds))
                    for key in ["source_phase_turns", "source_rate_hz", "mixing", "noise"]:
                        self.assertTrue(np.array_equal(short.truth[key], full.truth[key][:size]),
                                        (name, key))
                    for source in range(2):
                        key = f"event_times_source{source}"
                        expected = full.truth[key][full.truth[key] < seconds]
                        self.assertTrue(np.array_equal(short.truth[key], expected), (name, key))

    def test_equivalent_causal_labels_have_identical_observation_bytes(self) -> None:
        for seed in [0, 17, 103]:
            a = make_fixture("shared_3_4", seed=seed)
            b = make_fixture("uncoupled_commensurate", seed=seed)
            self.assertEqual(a.times.tobytes(), b.times.tobytes())
            self.assertEqual(a.observations.tobytes(), b.observations.tobytes())
            self.assertNotEqual(a.metadata["construction_label"], b.metadata["construction_label"])
            self.assertEqual(a.metadata["observational_equivalence_group"],
                             b.metadata["observational_equivalence_group"])
            self.assertFalse(a.metadata["causal_origin_identifiable"])
            self.assertFalse(b.metadata["causal_origin_identifiable"])

    def test_shared_relations_detuning_and_nonquadratic_shared_control(self) -> None:
        for name in ["shared_3_4", "shared_drift", "shared_cubic", "shape_change", "channel_change"]:
            fixture = make_fixture(name, seed=17)
            phases = fixture.truth["source_phase_turns"]
            rates = fixture.truth["source_rate_hz"]
            contrast = 4 * phases[:, 0] - 3 * phases[:, 1]
            # Independent float evaluations of scaled cubic coefficients incur
            # a few ULPs at the largest accumulated phases.
            self.assertLess(float(np.ptp(contrast)), 1e-12, name)
            np.testing.assert_allclose(rates[:, 0] / 3, rates[:, 1] / 4, atol=3e-16, rtol=2e-16)
            self.assertTrue((rates > 0).all())
        for name, expected in [("detuned_1pct", .01), ("detuned_8pct", .08)]:
            fixture = make_fixture(name)
            rates = fixture.truth["source_rate_hz"]
            relative_detune = (rates[:, 1] / 4) / (rates[:, 0] / 3) - 1
            np.testing.assert_allclose(relative_detune, expected, atol=3e-16, rtol=0)
        cubic = make_fixture("shared_cubic")
        mask = (cubic.times >= 18) & (cubic.times < 30)
        x = cubic.times[mask] - 24
        y = cubic.truth["source_phase_turns"][mask, 0]
        design = np.column_stack([np.ones_like(x), x, x * x])
        residual = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
        self.assertGreater(float(np.max(np.abs(residual))), .04)

    def test_phase_inversion_and_derivative(self) -> None:
        laws = [PhaseLaw(2.4, .37, .08, 56),
                PhaseLaw(2.4, .37, cubic_curvature=.0036)]
        for law in laws:
            for target in np.linspace(-15, 180, 71):
                time = law.invert(float(target))
                self.assertAlmostEqual(law.phase_at(time), target, places=12)
            times = np.array([1.3, 12.7, 27.1, 43.4, 55.2])
            difference = (law.phase(times + 1e-4) - law.phase(times - 1e-4)) / 2e-4
            np.testing.assert_allclose(difference, law.rates(times), atol=3e-10, rtol=0)

    def test_kernel_causality_positive_decay_and_future_event_prefix(self) -> None:
        dt = .02
        one = causal_pulse_signal(40, dt, np.array([.13]), np.array([1.0]),
                                  np.array([.08]), np.array([.2]))
        two = causal_pulse_signal(40, dt, np.array([.13, .41]), np.array([1.0, .7]),
                                  np.array([.08, .12]), np.array([.2, .3]))
        self.assertTrue(np.array_equal(one[:7], np.zeros(7)))
        self.assertTrue((one[7:] > 0).all())
        self.assertTrue((np.diff(one[7:]) < 0).all())
        self.assertTrue(np.array_equal(one[:21], two[:21]))
        lag = 7 * dt - .13
        expected = .8 * np.exp(-lag / .08) + .2 * np.exp(-lag / .24)
        self.assertAlmostEqual(one[7], expected, places=15)

    def test_absent_fundamental_is_actual_half_period_alias(self) -> None:
        absent = make_fixture("absent_fundamental", seed=17, seconds=5, dt=1 / 240)
        weak = make_fixture("weak_fundamental", seed=17, seconds=5, dt=1 / 240)
        # Nominal source0 period is100 samples. Its equal alternating events
        # remove the distinction between the two50-sample half periods.
        absent_signal = absent.truth["source_signals"][:, 0]
        weak_signal = weak.truth["source_signals"][:, 0]
        self.assertLess(float(np.max(np.abs(absent_signal[50:] - absent_signal[:-50]))), 2e-13)
        self.assertGreater(float(np.max(np.abs(weak_signal[50:] - weak_signal[:-50]))), .02)
        self.assertIn("half_cycle_alias_of_source0", absent.metadata["identifiability_cautions"])

    def test_rank_absence_and_noise_controls(self) -> None:
        rank_one = make_fixture("rank_one", seed=17)
        singular = np.linalg.svd(rank_one.truth["noiseless_observations"], compute_uv=False)
        self.assertLess(float(singular[1] / singular[0]), 1e-14)
        self.assertEqual(rank_one.metadata["initial_noiseless_mixing_rank"], 1)
        one = make_fixture("one_absent", seed=17)
        self.assertTrue(np.array_equal(one.truth["source_signals"][:, 1], np.zeros(len(one.times))))
        self.assertEqual(len(one.truth["event_times_source1"]), 0)
        noise = make_fixture("colored_noise", seed=17)
        self.assertFalse(np.any(noise.truth["source_signals"]))
        self.assertFalse(np.any(noise.truth["noiseless_observations"]))
        self.assertEqual(noise.metadata["initial_noiseless_mixing_rank"], 0)
        np.testing.assert_array_equal(noise.observations, noise.truth["noise"] + noise.truth["baseline"])

    def test_invertible_channel_nuisance_transform_preserves_sources(self) -> None:
        original = make_fixture("channel_change", seed=17)
        permutation = [3, 0, 5, 1, 4, 2]
        scales = [.25, 2., .5, 4., 1., 8.]
        transformed = transform_channels(original, permutation, scales)
        inverse = np.argsort(permutation)
        recovered = transformed.observations[:, inverse] / np.array(scales)[inverse]
        np.testing.assert_array_equal(recovered, original.observations)
        np.testing.assert_array_equal(transformed.truth["source_phase_turns"], original.truth["source_phase_turns"])
        reconstructed = np.sum(transformed.truth["mixing"] *
                               transformed.truth["source_signals"][:, None, :], axis=2)
        np.testing.assert_allclose(reconstructed, transformed.truth["noiseless_observations"], atol=2e-15, rtol=0)
        json.dumps(transformed.metadata, allow_nan=False)
        with self.assertRaises(ValueError):
            transform_channels(original, [0] * 6, scales)

    def test_invalid_inputs_fail(self) -> None:
        with self.assertRaises(ValueError):
            make_fixture("unknown")
        for kwargs in [{"seconds": 0}, {"dt": 0}, {"seconds": float("inf")}, {"seed": -1}]:
            with self.assertRaises(ValueError):
                make_fixture("shared_3_4", **kwargs)


if __name__ == "__main__":
    unittest.main(verbosity=2)
