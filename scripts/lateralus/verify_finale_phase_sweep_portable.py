"""Verify the finale's integrated phase-rate automation independently."""
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/research/lateralus/finale-phase-components.json"
SCORE = ROOT / "docs/research/lateralus/choreography-snapshot.json"


def ease(value: np.ndarray) -> np.ndarray:
    u = np.clip(value, 0, 1)
    return u**4*(35+u*(-84+u*(70-20*u)))


def sweep(times: np.ndarray, fps: int, cycles: float = 1.0) -> np.ndarray:
    end = int((517.0-443.0)*fps)+1
    if len(times) < end:
        raise ValueError("sweep requires full fixed interval")
    t = times[:end]
    rate = ease((t-443.0)/2.0)*(1-ease((t-514.0)/3.0))
    area = np.r_[0, np.cumsum((rate[:-1]+rate[1:])/(2*fps))]
    if area[-1] <= 0:
        raise ValueError("sweep normalization has zero area")
    return np.r_[cycles*area/area[-1], np.full(len(times)-end, cycles)]


def main() -> None:
    data = json.loads(EVIDENCE.read_bytes())
    score_bytes = SCORE.read_bytes()
    if hashlib.sha256(score_bytes).hexdigest() != data["reference_sha256"]:
        raise ValueError("reference score identity mismatch")
    score = json.loads(score_bytes)
    first, end, fps = data["first_frame"], data["end_frame_exclusive"], data["fps"]
    times = np.arange(first, end)/fps
    result = sweep(times, fps)
    original = np.asarray(data["generator_phase"])
    expected = np.asarray(score["frames"])[first:end, 5]
    if len(original) != len(times) or len(expected) != len(times):
        raise ValueError("phase coverage mismatch")
    source_error = float(np.max(np.abs(result-np.asarray(data["sweep"]))))
    score_error = float(np.max(np.abs(original+result-expected)))
    if max(source_error, score_error) > 1e-12:
        raise ValueError(f"sweep mismatch: {source_error}, {score_error}")
    if np.max(np.abs(sweep(times, fps, 2.0)-2.0*result)) > 1e-12:
        raise ValueError("cycles do not scale the authored sweep")
    print(f"finale sweep: {len(times)} frames, sweep error {source_error:.3g}, score error {score_error:.3g}")


if __name__ == "__main__":
    main()
