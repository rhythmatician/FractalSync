"""Check bridge seed decomposition including held boundary sources."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/research/lateralus/choreography-bridge-c-components.json"
SCORE = ROOT / "docs/research/lateralus/choreography-snapshot.json"
TERMS = ("anchor", "pulse", "low", "thump", "held_anchor", "held_pulse", "held_low", "held_thump", "swing_anchor", "swing_cyan", "swing_cartesian")


def main() -> None:
    data = json.loads(EVIDENCE.read_bytes())
    raw = SCORE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != data["reference_sha256"]:
        raise ValueError("reference score identity mismatch")
    frames = json.loads(raw)["frames"]
    fps = data["sample_rate_hz"]
    first, end = round(data["start_seconds"]*fps), round(data["end_seconds"]*fps)
    signals = {entry["id"]: entry["values"] for entry in data["signals"]}
    if any(len(signals[term+axis]) != end-first for term in TERMS for axis in ("_re", "_im")):
        raise ValueError("bridge component coverage mismatch")
    error = 0.0
    peaks = {term: 0.0 for term in TERMS}
    for frame in range(first, end):
        i = frame-first
        for channel, axis in enumerate(("_re", "_im")):
            value = sum(signals[term+axis][i] for term in TERMS)
            error = max(error, abs(value-frames[frame][channel]))
            for term in TERMS:
                peaks[term] = max(peaks[term], abs(signals[term+axis][i]))
    if error > 1e-12 or any(peaks[term] <= 1e-10 for term in ("anchor", "pulse", "low", "thump", "swing_anchor", "swing_cyan")):
        raise ValueError(f"bridge verification failed: {error}, {peaks}")
    print(f"bridge seed: {end-first} frames, max error {error:.3g}; source peaks {peaks}")


if __name__ == "__main__":
    main()
