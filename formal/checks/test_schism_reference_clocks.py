"""Checks for diagnostic bookkeeping, not tests of musical correctness."""
import math
import gzip
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from evaluate_schism_reference_clocks import (
    Frame, Observation, ReferenceInterval, Role, evaluate, evaluate_pool, native_frames,
    phase_diagnostics, same_identity_runs,
)


class ReferenceClockChecks(unittest.TestCase):
    def interval(self, *, uncertainty=0.0, phase=0.0, end=4.0):
        return ReferenceInterval("fixture", 0.0, end, 2.0, phase,
                                 "constructed fixture", uncertainty, (Role("quarter", 1.0),))

    def frames(self, frequency=2.0, phase_offset=0.137, n=188):
        return [Frame((i + 1) * 1024, 0, (
            Observation((7,), frequency, (frequency * ((i + 1) * 1024 / 48000) + phase_offset) % 1, "direct"),))
            for i in range(n)]

    def test_native_raw_and_previous_frequency_scope_differ(self):
        def mode(identity, frequency, missing=0):
            return [identity, frequency, 0.0, 0.8, missing, 0, 0, 1, [], 1]
        rows = [[1024, 0, [0, 0, 0], [mode(1, 0.3), mode(2, 2.0), mode(3, 7.2), mode(4, 3.0, 1)], []]]
        raw = native_frames(rows, False)[0].observations
        eligible = native_frames(rows, True)[0].observations
        self.assertEqual([m.frequency_hz for m in raw], [0.3, 2.0, 7.2])
        self.assertEqual([m.frequency_hz for m in eligible], [2.0])

    def test_identity_and_epoch_and_gap_split_phase_runs(self):
        observation = Observation((1,), 2.0, 0.0, "direct")
        frames = [Frame(1024, 0, (observation,)), Frame(2048, 0, (observation,)),
                  Frame(3072, 0, ()), Frame(4096, 0, (observation,)),
                  Frame(5120, 1, (observation,)), Frame(7168, 1, (observation,))]
        self.assertEqual(sorted(len(run) for run in same_identity_runs(frames)), [1, 1, 1, 2])

    def test_any_identity_hits_do_not_inflate_same_identity_duration(self):
        frames = [Frame((i + 1) * 1024, 0, (Observation((i % 2,), 2.0, 0.0, "direct"),))
                  for i in range(10)]
        row = evaluate_pool(frames, self.interval(end=1), 48000, 1024)["roles"]["quarter"]["coverage"]["0.02"]
        self.assertEqual(row["matching_ticks"], 10)
        self.assertAlmostEqual(row["longest_any_identity_run_seconds"], 10 * 1024 / 48000)
        self.assertAlmostEqual(row["longest_same_identity_run_seconds"], 1024 / 48000)

    def test_rate_sensitivity_bounds_contain_nominal_hits(self):
        frames = self.frames(frequency=2.0, n=20)
        result = evaluate_pool(frames, self.interval(uncertainty=0.03), 48000, 1024)
        row = result["roles"]["quarter"]["coverage"]["0.02"]
        bounds = row["reference_rate_sensitivity"]
        self.assertEqual(bounds["ticks_with_one_mode_matching_entire_rate_range"], 0)
        self.assertEqual(row["matching_ticks"], 20)
        self.assertEqual(bounds["ticks_with_a_mode_matching_some_rate_in_range"], 20)

    def test_constant_unknown_phase_is_removed_without_selecting_ids(self):
        frames = self.frames()
        first = phase_diagnostics(frames, self.interval(), Role("quarter", 1), 48000, 1024)
        shifted = phase_diagnostics(frames, self.interval(phase=0.413), Role("quarter", 1), 48000, 1024)
        self.assertEqual(first["usable_runs"], 1)
        a, b = first["runs"][0], shifted["runs"][0]
        self.assertAlmostEqual(a["circular_concentration"], 1.0)
        self.assertLess(a["phase_residual_rms_turns_after_constant_offset"], 1e-12)
        self.assertAlmostEqual(a["circular_concentration"], b["circular_concentration"])
        self.assertAlmostEqual(a["net_phase_residual_change_turns"], b["net_phase_residual_change_turns"])

    def test_near_rate_drift_is_visible_despite_frequency_hits(self):
        frames = self.frames(frequency=2.04)
        result = phase_diagnostics(frames, self.interval(), Role("quarter", 1), 48000, 1024)
        self.assertEqual(result["usable_runs"], 1)
        run = result["runs"][0]
        self.assertGreater(run["net_phase_residual_change_turns"], 0.15)
        self.assertLess(run["circular_concentration"], 0.97)

    def test_outside_native_band_is_reported(self):
        interval = ReferenceInterval("sixlets", 0, 1, 1.8, 0, "fixture", 0,
                                     (Role("sixteenth_triplets", 6),))
        row = evaluate_pool(self.frames(n=20), interval, 48000, 1024)["roles"]["sixteenth_triplets"]
        self.assertFalse(row["inside_native_default_frequency_range"])
        self.assertEqual(row["coverage"]["0.05"]["matching_ticks"], 0)

    def test_invalid_reference_does_not_silently_score(self):
        with self.assertRaises(ValueError):
            ReferenceInterval("bad", 0, 2, math.nan, 0, "fixture", 0, (Role("q", 1),))
        with self.assertRaises(ValueError):
            ReferenceInterval("bad", 0, 2, 2, 0, "fixture", 1, (Role("q", 1),))

    def test_reference_audio_hash_must_match_native_capture(self):
        header = {"schema": "fullrate-cycle-clock/1", "source_sha256": "recording-a",
                  "canonical_sample_rate": 48000, "canonical_hop_length": 1024,
                  "mode_columns": ["id", "frequencyHz", "phase", "confidence", "missingObservations",
                                   "frequencySlope", "frequencyUncertainty", "strength", "channelSupport", "age"]}
        with tempfile.TemporaryDirectory() as directory:
            trace, reference = Path(directory) / "trace.jsonl.gz", Path(directory) / "reference.json"
            with gzip.open(trace, "wt") as stream:
                for row in [header, [1024, 0, [], [], []], {"tick_count": 1, "last_sample": 1024}]:
                    stream.write(json.dumps(row) + "\n")
            reference.write_text(json.dumps({"source_audio_sha256": "recording-b"}))
            with self.assertRaisesRegex(ValueError, "audio hash"):
                evaluate(trace, reference, include_persistent=False)


if __name__ == "__main__":
    unittest.main()
