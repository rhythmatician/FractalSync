"""Replay held-chord zoom from its original timing and captured kick state."""
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/research/lateralus/outro-camera-components.json"
SCORE = ROOT / "docs/research/lateralus/choreography-snapshot.json"


def smooth(value: float) -> float:
    x = max(0.0, min(1.0, value))
    return x*x*x*(10.0+x*(-15.0+6.0*x))


def zoom(time: float, attack: float, kick_gain: float = .32) -> float:
    remaining = max(0.0, min(1.0, 1.0-(time-533.0)/31.25))
    pullback = smooth(1.0-remaining**3)
    fade = 1.0-smooth((time-552.25)/12.0)
    drive = kick_gain*attack*fade
    progress = max(0.0, min(1.0, (time-546.0)/18.25))
    exit_mix = progress**2*(3.0-2.0*progress)
    base = 2.4*math.pow(1.05/2.4, pullback)*(1.0+drive)*math.pow(.32/1.05, exit_mix)
    blend = smooth((time-531.0)/.7)
    return 11.0*math.pow(base/11.0, blend) if blend < 1.0 else base


def main() -> None:
    data = json.loads(EVIDENCE.read_bytes())
    score_bytes = SCORE.read_bytes()
    if hashlib.sha256(score_bytes).hexdigest() != data["reference_sha256"]:
        raise ValueError("reference score identity mismatch")
    frames = json.loads(score_bytes)["frames"]
    first, fps = data["zoom_first_frame"], data["fps"]
    entries = data["zoom_frames"]
    if first+len(entries) != len(frames):
        raise ValueError("outro coverage mismatch")
    actual = [zoom((first+i)/fps, entry["kick_attack"]) for i, entry in enumerate(entries)]
    expected = [frame[4] for frame in frames[first:]]
    error = max(abs(a-b) for a, b in zip(actual, expected))
    if error > 1e-12:
        raise ValueError(f"outro zoom mismatch: {error}")
    changed = [zoom((first+i)/fps, entry["kick_attack"], 0.0) for i, entry in enumerate(entries)]
    if not any(abs(a-b)>1e-6 for a,b in zip(actual,changed)):
        raise ValueError("kick gain has no observed effect")
    print(f"outro zoom: {len(actual)} frames, maximum error {error:.3g}; kick gain affects output")


if __name__ == "__main__":
    main()
