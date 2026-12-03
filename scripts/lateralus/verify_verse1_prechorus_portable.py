"""Check captured Verse 1 and pre-chorus seed interaction evidence."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = ROOT / "docs/research/lateralus"
SCORE = DIRECTORY / "choreography-snapshot.json"
FILES = ("choreography-verse1-prechorus-c-components.json", "choreography-prechorus2-c-components.json")
TERMS = ("recorded_remainder", "cyan", "magenta", "articulation", "bass", "rest", "interaction")


def main() -> None:
    score_bytes = SCORE.read_bytes()
    score_hash = hashlib.sha256(score_bytes).hexdigest()
    frames = json.loads(score_bytes)["frames"]
    for filename in FILES:
        data = json.loads((DIRECTORY / filename).read_bytes())
        if data["reference_sha256"] != score_hash:
            raise ValueError(f"reference score identity mismatch: {filename}")
        fps = data["sample_rate_hz"]
        first, end = round(data["start_seconds"]*fps), round(data["end_seconds"]*fps)
        signals = {item["id"]: item["values"] for item in data["signals"]}
        if any(len(signals[name+axis]) != end-first for name in TERMS for axis in ("_re", "_im")):
            raise ValueError(f"component coverage mismatch: {filename}")
        error = interaction = 0.0
        for frame in range(first, end):
            i = frame-first
            for channel, axis in enumerate(("_re", "_im")):
                value = sum(signals[name+axis][i] for name in TERMS)
                error = max(error, abs(value-frames[frame][channel]))
                interaction = max(interaction, abs(signals["interaction"+axis][i]))
        if error > 1e-12:
            raise ValueError(f"component replay mismatch: {filename}: {error}")
        print(f"{filename}: {end-first} frames, error {error:.3g}, interaction peak {interaction:.3g}")


if __name__ == "__main__":
    main()
