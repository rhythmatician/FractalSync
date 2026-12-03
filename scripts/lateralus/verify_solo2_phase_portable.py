"""Verify the saved Solo 2 phase automation from its original operations."""
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/research/lateralus/solo2-phase-components.json"
SCORE = ROOT / "docs/research/lateralus/choreography-snapshot.json"


def ease(x: np.ndarray) -> np.ndarray:
    u = np.clip(x, 0, 1)
    return u**4*(35+u*(-84+u*(70-20*u)))


def integral(values: np.ndarray, fps: int) -> np.ndarray:
    return np.r_[0, np.cumsum((values[:-1]+values[1:])/(2*fps))]


def reproduce(data: dict, extra_cycles: float = 10.0) -> np.ndarray:
    fps = data["fps"]
    settings = data["automation"]
    start, brake, hold = (settings[key] for key in ("start", "brake", "hold"))
    restart, steady = (settings[key] for key in ("restart", "steady"))
    original = np.asarray(data["generator_phase"])
    t = np.arange(data["first_frame"], data["end_frame_exclusive"])/fps
    h = round((hold-start)*fps)
    r = round((restart-start)*fps)
    q = round((steady-start)*fps)
    if len(original) != len(t) or len(t) <= q:
        raise ValueError("phase input coverage mismatch")
    rate = float(np.median(np.diff(original[round((441-start)*fps):q]))*fps)
    phase_end = original[q]+extra_cycles-rate*(steady-restart)/2
    solo_t = t[:h+1]
    basis = ease((solo_t-start)/(brake-start))*(1-ease((solo_t-brake)/(hold-brake)))
    floor = .003*(1-ease((solo_t-brake)/(hold-brake)))
    amp = (phase_end-original[0]-integral(floor, fps)[-1])/integral(basis, fps)[-1]
    accelerated = original[0]+integral(floor+amp*basis, fps)
    output = original.copy()
    mix = ease((solo_t-start)/1.2)
    output[:h+1] = original[:h+1]+(accelerated-original[:h+1])*mix
    output[h:r+1] = phase_end
    postrate = rate*ease((t[r:q+1]-restart)/(steady-restart))
    output[r:q+1] = phase_end+integral(postrate, fps)
    return output


def main() -> None:
    data = json.loads(EVIDENCE.read_bytes())
    score_bytes = SCORE.read_bytes()
    if hashlib.sha256(score_bytes).hexdigest() != data["reference_sha256"]:
        raise ValueError("reference score identity mismatch")
    frames = np.asarray(json.loads(score_bytes)["frames"])
    first, end = data["first_frame"], data["end_frame_exclusive"]
    actual = reproduce(data)
    expected = frames[first:end, 5]
    error = float(np.max(np.abs(actual-expected)))
    if error > 1e-12:
        raise ValueError(f"phase mismatch: {error}")
    changed = reproduce(data, 9.0)
    if np.max(np.abs(actual-changed)) < .99:
        raise ValueError("extra-cycle setting has no meaningful effect")
    print(f"Solo 2 phase: {len(actual)} frames, maximum error {error:.3g}; extra-cycle edit affects output")


if __name__ == "__main__":
    main()
