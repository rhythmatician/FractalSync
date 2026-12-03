"""Check the captured intro and instrumental chorus seed decomposition."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/research/lateralus/choreography-opening-c-components.json"
SCORE = ROOT / "docs/research/lateralus/choreography-snapshot.json"
TERMS = ("timed_anchor", "radial", "cyan", "cymbal", "interaction")


def main() -> None:
    data = json.loads(EVIDENCE.read_bytes())
    score_bytes = SCORE.read_bytes()
    if hashlib.sha256(score_bytes).hexdigest() != data["reference_sha256"]:
        raise ValueError("reference score identity mismatch")
    frames = json.loads(score_bytes)["frames"]
    fps = data["sample_rate_hz"]
    first, end = round(data["start_seconds"]*fps), round(data["end_seconds"]*fps)
    signals = {item["id"]: item["values"] for item in data["signals"]}
    if any(len(signals[term+axis]) != end-first for term in TERMS for axis in ("_re", "_im")):
        raise ValueError("opening component coverage mismatch")
    error = 0.0
    peaks = {term: 0.0 for term in TERMS}
    for frame in range(first, end):
        i = frame-first
        for channel, axis in enumerate(("_re", "_im")):
            value = sum(signals[term+axis][i] for term in TERMS)
            error = max(error, abs(value-frames[frame][channel]))
            for term in TERMS:
                peaks[term] = max(peaks[term], abs(signals[term+axis][i]))
    if error > 1e-12 or peaks["radial"] <= 1e-10 or peaks["interaction"] <= 1e-10:
        raise ValueError(f"opening verification failed: {error}, {peaks}")
    print(f"opening seed: {end-first} frames, max error {error:.3g}; source peaks {peaks}")


if __name__ == "__main__":
    main()
