"""Capture the studio RMS inputs needed to reproduce pinch/outro phase."""
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/research/lateralus/pinch-outro-phase-components.json"
OUTPUT = ROOT / "docs/research/lateralus/pinch-phase-inputs.json"


def main() -> None:
    bands_path = Path(sys.argv[1])
    raw = bands_path.read_bytes()
    evidence = json.loads(EVIDENCE.read_bytes())
    if hashlib.sha256(raw).hexdigest() != evidence["bands_sha256"]:
        raise ValueError("studio band identity mismatch")
    rows = [line.split() for line in raw.decode("utf-8").splitlines() if line.strip()]
    first = evidence["first_frame"]
    end = evidence["end_frame_exclusive"]
    if len(rows) < end or any(len(row) < 2 for row in rows[first:end]):
        raise ValueError("studio band coverage incomplete")
    result = {
        "version": 1,
        "reference_sha256": evidence["reference_sha256"],
        "bands_sha256": evidence["bands_sha256"],
        "fps": evidence["fps"],
        "first_frame": first,
        "end_frame_exclusive": end,
        "low_mid": [[float(row[0]), float(row[1])] for row in rows[first:end]],
        "scope": "Recorded studio mix RMS inputs; not live audio detection.",
    }
    OUTPUT.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"captured {end-first} studio low/mid frames")


if __name__ == "__main__":
    main()
