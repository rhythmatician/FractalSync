"""Check Solo 1 source requests and saved seed components without temp files."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/research/lateralus/choreography-solo1-c-components.json"
SCORE = ROOT / "docs/research/lateralus/choreography-snapshot.json"
TERMS = ("seed_base", "cyan", "magenta", "radial")


def main() -> None:
    data = json.loads(EVIDENCE.read_bytes())
    raw = SCORE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != data["reference_sha256"]:
        raise ValueError("reference score identity mismatch")
    frames = json.loads(raw)["frames"]
    fps = data["sample_rate_hz"]
    first = round(data["start_seconds"]*fps)
    signals = {entry["id"]: entry["values"] for entry in data["signals"]}
    count = len(signals["seed_base_re"])
    if any(len(signals[key]) != count for key in signals):
        raise ValueError("component coverage mismatch")
    error = ratio_error = 0.0
    peaks = {name: 0.0 for name in ("cyan", "magenta", "radial")}
    for i in range(count):
        for channel, axis in enumerate(("_re", "_im")):
            value = sum(signals[term+axis][i] for term in TERMS)
            error = max(error, abs(value-frames[first+i][channel]))
            for term in peaks:
                peaks[term] = max(peaks[term], abs(signals[term+axis][i]))
        ratio_error = max(ratio_error, abs(signals["radial_request"][i]*.0014-signals["cyan_request"][i]*.004))
        if not 0.0 <= signals["scene_transition_weight"][i] <= 1.0:
            raise ValueError("invalid transition weight")
    if error > 1e-12 or ratio_error > 1e-12 or min(peaks.values()) <= 1e-8:
        raise ValueError(f"solo routing mismatch: {error}, {ratio_error}, {peaks}")
    print(f"Solo 1 seed: {count} frames, max error {error:.3g}; cyan/magenta/radial contributions present")


if __name__ == "__main__":
    main()
