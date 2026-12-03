"""Verify the saved Post 2 seed decomposition, including interaction."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/research/lateralus/choreography-postchorus2-full-c-components.json"
SCORE = ROOT / "docs/research/lateralus/choreography-snapshot.json"
TERMS = ("timed_baseline", "prior_cyan", "prior_magenta", "prior_radial", "prior_low", "low", "high", "interaction")


def main() -> None:
    data = json.loads(EVIDENCE.read_bytes())
    score_bytes = SCORE.read_bytes()
    if hashlib.sha256(score_bytes).hexdigest() != data["reference_sha256"]:
        raise ValueError("reference score identity mismatch")
    frames = json.loads(score_bytes)["frames"]
    fps = data["sample_rate_hz"]
    first, end = round(data["start_seconds"]*fps), round(data["end_seconds"]*fps)
    signals = {entry["id"]: entry["values"] for entry in data["signals"]}
    if any(len(signals[term+axis]) != end-first for term in TERMS for axis in ("_re", "_im")):
        raise ValueError("component coverage mismatch")
    error = 0.0
    interaction_peak = 0.0
    for frame in range(first, end):
        i = frame-first
        for channel, axis in enumerate(("_re", "_im")):
            value = sum(signals[term+axis][i] for term in TERMS)
            error = max(error, abs(value-frames[frame][channel]))
            interaction_peak = max(interaction_peak, abs(signals["interaction"+axis][i]))
    if error > 1e-12 or interaction_peak <= 1e-8:
        raise ValueError(f"decomposition verification failed: error={error}, interaction={interaction_peak}")
    print(f"Post 2 seed: {end-first} frames, max error {error:.3g}, interaction peak {interaction_peak:.3g}")


if __name__ == "__main__":
    main()
