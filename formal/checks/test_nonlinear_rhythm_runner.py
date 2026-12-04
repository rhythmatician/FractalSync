#!/usr/bin/env python3
"""Provenance and orchestration checks with replay replaced by a recording stub."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from nonlinear_rhythm_fixtures import FIXTURE_NAMES
from nonlinear_rhythm_models import Config
from run_nonlinear_rhythm_research import (
    array_record, config_record, file_hash, run_one, save_input,
    selected_origins, validate_protocol, write_json,
)


class NonlinearRunnerTests(unittest.TestCase):
    def test_protocol_gate_detects_scope_and_source_changes(self) -> None:
        config = Config()
        hashes = {"producer.py": "a" * 64}
        protocol = {"schema": "nonlinear-rhythm-frozen-protocol/1",
                    "config": config_record(config), "source_sha256": hashes,
                    "fixtures": list(FIXTURE_NAMES), "fixture_seconds": 48.0,
                    "development_seeds": [43], "held_out_seeds": [401, 503, 607],
                    "native_evidence_sha256": "b" * 64}
        validate_protocol(protocol, config, hashes, [401], [FIXTURE_NAMES[0]], 48.0, None, False)
        validate_protocol(protocol, config, hashes, [], [], 48.0, "b" * 64, False)
        invalid = []
        changed = copy.deepcopy(protocol)
        changed["config"]["harmonics"] += 1
        invalid.append(changed)
        changed = copy.deepcopy(protocol)
        changed["source_sha256"]["producer.py"] = "c" * 64
        invalid.append(changed)
        changed = copy.deepcopy(protocol)
        changed["fixtures"] = changed["fixtures"][:-1]
        invalid.append(changed)
        for changed in invalid:
            with self.assertRaises(ValueError):
                validate_protocol(changed, config, hashes, [401], [FIXTURE_NAMES[0]], 48.0, None, False)
        for seeds, names, seconds, native, smoke in (
            ([101], [FIXTURE_NAMES[0]], 48., None, False),
            ([401], [FIXTURE_NAMES[0]], 48., None, True),
            ([43], ["unknown"], 48., None, False),
            ([43], [FIXTURE_NAMES[0]], 47., None, False),
            ([], [], 48., "c" * 64, False),
        ):
            with self.assertRaises(ValueError):
                validate_protocol(protocol, config, hashes, seeds, names, seconds, native, smoke)

    def test_origin_subsets_use_fixed_half_up_cadence(self) -> None:
        times = np.arange(2250) * (1024 / 48000)
        observations = np.zeros((2250, 6))
        self.assertEqual(selected_origins(times, observations, Config(), None, 2), [562, 656])
        self.assertEqual(len(selected_origins(times, observations, Config(), None, 999)), 18)
        self.assertIsNone(selected_origins(times, observations, Config(), None, None))
        for requested in ([561], [2203], [656, 562], [562, 562]):
            with self.assertRaises(ValueError):
                selected_origins(times, observations, Config(), requested, None)

    def test_archive_and_replay_interface_keep_truth_separate(self) -> None:
        times = np.arange(64, dtype=np.float64) * .02
        observations = np.arange(384, dtype=np.float64).reshape(64, 6)
        truth = {"rates": np.full((64, 2), 99., dtype=np.float64)}
        metadata = {"known_rate": 99., "construction": "must not enter inference"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "inputs.npz"
            receipt = save_input(path, times, observations, metadata, truth)
            self.assertEqual(receipt["sha256"], file_hash(path))
            self.assertEqual(receipt["arrays"]["observations"], array_record(observations))
            with np.load(path, allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["times"], times)
                np.testing.assert_array_equal(archive["observations"], observations)
                np.testing.assert_array_equal(archive["truth__rates"], truth["rates"])
            with self.assertRaises(FileExistsError):
                save_input(path, times, observations, metadata, truth)
            result = {"records": [], "summary": {"kept_exactly": [1, 2, 3]}}
            config = Config()
            with patch("run_nonlinear_rhythm_research.replay", return_value=result) as inference:
                output = run_one("fixture", times, observations, metadata, config, {}, None, receipt, [562], True)
            self.assertEqual(output["status"], "completed")
            self.assertIs(output["replay"], result)
            self.assertIs(output["summary"], result["summary"])
            positional, keywords = inference.call_args
            self.assertEqual(len(positional), 2)
            self.assertIs(positional[0], times)
            self.assertIs(positional[1], observations)
            self.assertEqual(keywords, {"config": config, "origins": [562]})
            self.assertFalse(output["truth_provided_to_replay"])
            self.assertFalse(output["nominal_rate_matching_performed"])

    def test_failures_and_nonfinite_diagnostics_are_preserved(self) -> None:
        times = np.arange(64, dtype=np.float64) * .02
        observations = np.zeros((64, 6))
        with patch("run_nonlinear_rhythm_research.replay", side_effect=RuntimeError("retained failure")):
            output = run_one("fixture", times, observations, {}, Config(), {}, None, {}, None, False)
        self.assertEqual(output["status"], "failed")
        self.assertEqual(output["error"]["message"], "retained failure")
        self.assertIn("RuntimeError", output["error"]["traceback"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            write_json(path, {"condition": float("inf"), "loss": float("nan")})
            saved = json.loads(path.read_text())
            self.assertIsNone(saved["condition"])
            self.assertIsNone(saved["loss"])
            self.assertEqual(saved["nonfinite_fields_preserved_as_null"], [
                {"path": "$.condition", "value": "inf"}, {"path": "$.loss", "value": "nan"}])
            with self.assertRaises(FileExistsError):
                write_json(path, {"overwritten": True})


if __name__ == "__main__":
    unittest.main(verbosity=2)
