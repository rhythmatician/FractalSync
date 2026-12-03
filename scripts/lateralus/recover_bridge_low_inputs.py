"""Capture hash-bound studio low RMS for the bridge seed response."""
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def main() -> None:
    raw = Path(sys.argv[1]).read_bytes()
    evidence = json.loads((DIR / "choreography-bridge-c-components.json").read_bytes())
    if hashlib.sha256(raw).hexdigest() != evidence["source_bands_sha256"]:
        raise ValueError("studio band identity mismatch")
    rows = [line.split() for line in raw.decode("utf-8").splitlines() if line.strip()]
    first, end = 289*60, 371*60+1
    if len(rows) < end or any(not row for row in rows[first:end]):
        raise ValueError("studio low input coverage mismatch")
    result = {"version": 1, "reference_sha256": evidence["reference_sha256"], "bands_sha256": evidence["source_bands_sha256"], "fps": 60, "first_frame": first, "end_frame_exclusive": end, "low": [float(row[0]) for row in rows[first:end]], "scope": "Recorded studio low-band RMS, not live audio."}
    (DIR / "bridge-low-inputs.json").write_text(json.dumps(result, separators=(",", ":"))+"\n", encoding="utf-8")
    print(f"captured {end-first} low-band frames")


if __name__ == "__main__":
    main()
