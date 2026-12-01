"""Capture hash-bound studio high RMS for the pinch seed response."""
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def main() -> None:
    raw = Path(sys.argv[1]).read_bytes()
    evidence = json.loads((DIR / "choreography-pinch-held-c-components.json").read_bytes())
    if hashlib.sha256(raw).hexdigest() != evidence["source_bands_sha256"]:
        raise ValueError("studio band identity mismatch")
    rows = [row.split() for row in raw.decode("utf-8").splitlines() if row.strip()]
    first, end = 31023, 31860
    if len(rows) < end or any(len(row) < 3 for row in rows[first:end]):
        raise ValueError("studio band coverage incomplete")
    result = {"version": 1, "reference_sha256": evidence["reference_sha256"], "bands_sha256": evidence["source_bands_sha256"], "spiral_evidence_sha256": evidence["spiral_evidence_sha256"], "fps": 60, "first_frame": first, "end_frame_exclusive": end, "high": [float(row[2]) for row in rows[first:end]], "scope": "Recorded studio high-band RMS; not live detection."}
    (DIR / "pinch-high-inputs.json").write_text(json.dumps(result, separators=(",", ":"))+"\n", encoding="utf-8")
    print(f"captured {end-first} high-band frames")


if __name__ == "__main__":
    main()
