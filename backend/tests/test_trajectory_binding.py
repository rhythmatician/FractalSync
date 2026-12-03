"""Public PyO3 execution seams against the canonical Rust trajectory vectors."""
from __future__ import annotations

import json
from pathlib import Path

import pytest


def test_trajectory_score_and_causal_executor_match_goldens(runtime_core_module):
    rc = runtime_core_module
    golden = json.loads((Path(__file__).resolve().parents[2] / "shared/golden_vectors.json").read_text())
    fixture = golden["trajectory"]
    assert rc.TRAJECTORY_VERSION == golden["trajectory_version"]
    score = rc.C3TrajectoryScore(json.dumps(fixture["document"]))
    assert score.version() == rc.TRAJECTORY_VERSION
    for sample in fixture["samples"]:
        assert score.sample(sample["time"]) == pytest.approx(sample["values"], rel=1e-11, abs=1e-11)
    with pytest.raises(ValueError):
        score.sample(float("nan"))
    with pytest.raises(ValueError, match="version"):
        rc.C3TrajectoryScore(json.dumps({**fixture["document"], "version": "unknown"}))

    executor = rc.C3TrajectoryExecutor(fixture["initial_time"], fixture["initial_position"])
    assert executor.version() == rc.TRAJECTORY_VERSION
    for event in fixture["events"]:
        values = (executor.advance(event["time"]) if event["target"] is None else
                  executor.retarget(event["time"], event["target"], event["duration"]))
        assert values == pytest.approx(event["values"], rel=1e-11, abs=1e-11)
        assert executor.state() == values
        assert executor.time() == event["time"]
    saved, time = executor.state(), executor.time()
    for at, target, duration in [
        (time, [0.0, 0.0], 0.0), (time - 1.0, [0.0, 0.0], 1.0),
        (time, [float("nan"), 0.0], 1.0), (time, [0.0], 1.0),
    ]:
        with pytest.raises(ValueError):
            executor.retarget(at, target, duration)
        assert executor.state() == saved
        assert executor.time() == time
