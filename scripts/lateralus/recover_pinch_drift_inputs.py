"""Capture the bound live-spiral overlay needed by pinch drift."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def main() -> None:
    trace = json.loads((DIR / "choreography-pinch-held-c-components.json").read_bytes())
    raw = (DIR / "choreography-live-spiral-c-components.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != trace["spiral_evidence_sha256"]:
        raise ValueError("spiral evidence identity mismatch")
    spiral = json.loads(raw)
    if spiral["reference_sha256"] != trace["reference_sha256"]:
        raise ValueError("spiral score identity mismatch")
    signals = {entry["id"]: entry["values"] for entry in spiral["signals"]}
    fps = trace["sample_rate_hz"]
    first, end = round(trace["start_seconds"]*fps), round(trace["end_seconds"]*fps)
    spiral_first = round(spiral["start_seconds"]*fps)
    weights = signals["blend_weight"]
    overlay = [weights[frame-spiral_first] if 0 <= frame-spiral_first < len(weights) else 0.0 for frame in range(first,end)]
    result = {"version": 1, "reference_sha256": trace["reference_sha256"], "spiral_evidence_sha256": trace["spiral_evidence_sha256"], "fps": fps, "first_frame": first, "end_frame_exclusive": end, "overlay": overlay, "scope": "Recorded studio live-spiral blend; not a live landmark tracker."}
    (DIR / "pinch-drift-inputs.json").write_text(json.dumps(result,separators=(",", ":"))+"\n",encoding="utf-8")
    print(f"captured {len(overlay)} original spiral-overlay frames")


if __name__ == "__main__":
    main()
