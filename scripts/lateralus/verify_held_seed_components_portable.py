"""Verify held-chord seed components against the approved studio score."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/research/lateralus/choreography-pinch-held-c-components.json"
SCORE = ROOT / "docs/research/lateralus/choreography-snapshot.json"
TERMS = ("anchor", "drift", "high", "cyan", "magenta", "exit")


def main() -> None:
    evidence = json.loads(EVIDENCE.read_bytes())
    score_bytes = SCORE.read_bytes()
    if hashlib.sha256(score_bytes).hexdigest() != evidence["reference_sha256"]:
        raise ValueError("reference score identity mismatch")
    frames = json.loads(score_bytes)["frames"]
    fps = evidence["sample_rate_hz"]
    first = round(evidence["start_seconds"]*fps)
    begin = round(531.7*fps)
    signals = {entry["id"]: entry["values"] for entry in evidence["signals"]}
    count = len(signals["anchor_re"])
    if first+count != len(frames) or any(len(signals[term+axis]) != count for term in TERMS for axis in ("_re", "_im")):
        raise ValueError("component coverage mismatch")
    error = 0.0
    affected_cyan = affected_magenta = False
    for frame in range(begin, len(frames)):
        i = frame-first
        for channel, axis in enumerate(("_re", "_im")):
            result = sum(signals[term+axis][i] for term in TERMS)
            error = max(error, abs(result-frames[frame][channel]))
            affected_cyan |= abs(signals["cyan"+axis][i]) > 1e-8
            affected_magenta |= abs(signals["magenta"+axis][i]) > 1e-8
    if error > 1e-12 or not affected_cyan or not affected_magenta:
        raise ValueError(f"held-chord component verification failed: {error}")
    print(f"held-chord seed: {len(frames)-begin} frames, maximum error {error:.3g}; cyan and magenta present")


if __name__ == "__main__":
    main()
