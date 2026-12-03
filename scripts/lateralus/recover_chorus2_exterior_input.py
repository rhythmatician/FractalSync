"""Capture Chorus 2's SHA-bound, historically smoothed low-band input."""
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def main() -> None:
    raw = Path(sys.argv[1]).read_bytes()
    evidence = json.loads((DIR / "choreography-chorus2-c-components.json").read_bytes())
    if hashlib.sha256(raw).hexdigest() != evidence["source_bands_sha256"]:
        raise ValueError("studio band identity mismatch")
    rows = [row.split() for row in raw.decode("utf-8").splitlines() if row.strip()]
    first, end = 14053, 14876
    if len(rows) < end:
        raise ValueError("studio band coverage mismatch")
    state = 0.0
    values = []
    for i, row in enumerate(rows[:end]):
        state += (float(row[0])-state)*.09
        if i >= first:
            values.append(state)
    result = {"version": 1, "reference_sha256": evidence["reference_sha256"], "bands_sha256": evidence["source_bands_sha256"], "fps": 60, "first_frame": first, "end_frame_exclusive": end, "low_smoothed": values, "scope": "Recorded studio low-band signal; smoothing initialized at start of song."}
    (DIR / "chorus2-exterior-input.json").write_text(json.dumps(result, separators=(",", ":"))+"\n", encoding="utf-8")
    print(f"captured {len(values)} smoothed low-band frames")


if __name__ == "__main__":
    main()
