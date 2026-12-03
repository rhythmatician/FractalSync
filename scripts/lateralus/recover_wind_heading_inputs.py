"""Capture hash-bound wind audio state for heading-conditioning audit."""
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def main() -> None:
    raw = Path(sys.argv[1]).read_bytes()
    evidence = json.loads((DIR / "choreography-wind-c-components.json").read_bytes())
    if hashlib.sha256(raw).hexdigest() != evidence["source_bands_sha256"]:
        raise ValueError("studio band identity mismatch")
    rows = [row.split() for row in raw.decode("utf-8").splitlines() if row.strip()]
    fps = evidence["sample_rate_hz"]
    first, end = round(evidence["start_seconds"]*fps), round(evidence["end_seconds"]*fps)
    if len(rows) < end or any(len(row) < 3 for row in rows[:end]):
        raise ValueError("studio band coverage incomplete")
    mid = high = 0.0
    values = []
    for i, row in enumerate(rows[:end]):
        mid += (float(row[1])-mid)*.018
        high += (float(row[2])-high)*.018
        if i >= first:
            values.append([mid, high])
    result = {"version": 1, "reference_sha256": evidence["reference_sha256"], "bands_sha256": evidence["source_bands_sha256"], "fps": fps, "first_frame": first, "end_frame_exclusive": end, "smoothed_mid_high": values, "scope": "Recorded studio feature state, not live audio."}
    (DIR / "wind-heading-inputs.json").write_text(json.dumps(result, separators=(",", ":"))+"\n", encoding="utf-8")
    print(f"captured {len(values)} studio mid/high state frames")


if __name__ == "__main__":
    main()
