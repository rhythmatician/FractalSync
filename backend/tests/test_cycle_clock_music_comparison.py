"""Coverage and origin guards for offline comparison of Rust-emitted forecasts."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import compare_cycle_clock_music as music  # noqa: E402


def prediction(sample: int, error: float | None, origin: int = 100) -> dict[str, music.Json]:
    return {
        "event_sample": sample, "horizon_ms": 100, "origin_sample": origin,
        "window": 0,
        "frequency_hz": 2.0,
        "status": "predicted" if error is not None else "mode_missing_or_unsupported",
        "error_seconds": error, "half_turn_control_error_seconds": .25,
        "frozen_rate_error_seconds": error,
    }


def report(rows: list[music.Json]) -> dict[str, music.Json]:
    return {"protocol": {"horizons_ms": [100]}, "evaluation": {"predictions": rows,
            "windows": [{"window": 0, "start_seconds": 0.0,
                         "calibration_end_seconds": 15.0, "end_seconds": 60.0}]}}


class MusicComparisonTests(unittest.TestCase):
    def test_single_paired_event_is_flagged_in_passage_summary(self) -> None:
        old = report([prediction(200, .02), prediction(300, .5)])
        new = report([prediction(200, .03), prediction(300, None)])
        row = music.mapping(music.paired_windows(old, new)[0])
        self.assertEqual(row["opportunities"], 2)
        self.assertEqual(row["baseline_predictions"], 2)
        self.assertEqual(row["candidate_predictions"], 1)
        self.assertEqual(row["common_predictions"], 1)
        self.assertEqual(row["sample_note"], "single paired forecast; no passage-level conclusion")

    def test_faster_modes_cannot_hide_cycle_normalized_error(self) -> None:
        old_row, new_row = prediction(200, .1), prediction(200, .05)
        old_row["frequency_hz"], new_row["frequency_hz"] = 1.0, 4.0
        row = music.mapping(music.matched(report([old_row]), report([new_row]))[0])
        self.assertLess(music.number(music.mapping(row["candidate"])["rmse_seconds"]),
                        music.number(music.mapping(row["baseline"])["rmse_seconds"]))
        self.assertGreater(music.number(music.mapping(row["candidate_cycle_error"])["rmse_cycles"]),
                           music.number(music.mapping(row["baseline_cycle_error"])["rmse_cycles"]))

    def test_comparison_does_not_reward_dropping_a_difficult_opportunity(self) -> None:
        old = report([prediction(200, .02), prediction(300, .5)])
        new = report([prediction(200, .03), prediction(300, None)])
        row = music.mapping(music.matched(old, new)[0])
        self.assertEqual(row["common_predictions"], 1)
        self.assertEqual(row["common_event_samples"], [200])
        self.assertEqual(music.mapping(row["baseline"])["rmse_seconds"], .02)
        self.assertEqual(music.mapping(row["candidate"])["rmse_seconds"], .03)

    def test_different_forecast_origins_cannot_be_paired(self) -> None:
        old = report([prediction(200, .02, origin=100)])
        new = report([prediction(200, .01, origin=101)])
        with self.assertRaisesRegex(ValueError, "same origin"):
            music.matched(old, new)

    def test_missing_evaluation_opportunities_cannot_disappear(self) -> None:
        old = report([prediction(200, .02), prediction(300, None)])
        new = report([prediction(200, .01)])
        with self.assertRaisesRegex(ValueError, "different evaluation opportunities"):
            music.matched(old, new)
