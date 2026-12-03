"""Check the intro radial contribution through swell entry."""
import hashlib
import json
from pathlib import Path

from verify_intro_orbit_portable import seed


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def main() -> None:
    data = json.loads((DIR / "intro-swell-inputs.json").read_bytes())
    intro = json.loads((DIR / "intro-orbit-inputs.json").read_bytes())
    evidence = json.loads((DIR / "choreography-opening-c-components.json").read_bytes())
    score = (DIR / "choreography-snapshot.json").read_bytes()
    if hashlib.sha256(score).hexdigest() != data["reference_sha256"] or intro["reference_sha256"] != data["reference_sha256"]:
        raise ValueError("reference score identity mismatch")
    if data["bands_sha256"] != evidence["source_bands_sha256"] or intro["bands_sha256"] != data["bands_sha256"]:
        raise ValueError("studio feature identity mismatch")
    for name in ("base", "radial"):
        if data["historical_replay_sha256"][name] != evidence["historical_replay_sha256"][name]:
            raise ValueError(f"historical replay identity mismatch: {name}")
    fps, first = data["fps"], data["first_frame"]
    if data["end_frame_exclusive"]-first != len(data["samples"]):
        raise ValueError("swell source coverage mismatch")
    crash_time = intro["crash_frame"]/fps
    error = 0.0
    for i, row in enumerate(data["samples"]):
        t, low = (first+i)/fps, row["low"]
        predicted = seed(t, low, crash_time)-seed(t, low, crash_time, 0.0)
        error = max(error, abs(predicted-complex(*row["delta"])))
    if error > 1e-12:
        raise ValueError(f"swell radial mismatch: {error}")
    print(f"intro swell radial: {len(data['samples'])} frames, max error {error:.3g}")


if __name__ == "__main__":
    main()
