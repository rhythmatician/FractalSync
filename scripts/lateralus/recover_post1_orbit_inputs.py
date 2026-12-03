"""Capture the SHA-bound studio low-band input for the Post 1 orbit."""
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/research/lateralus/choreography-postchorus1-c-components.json"
OUTPUT = ROOT / "docs/research/lateralus/post1-orbit-inputs.json"


def main() -> None:
    raw = Path(sys.argv[1]).read_bytes()
    evidence = json.loads(EVIDENCE.read_bytes())
    if hashlib.sha256(raw).hexdigest() != evidence["bands_sha256"]:
        raise ValueError("studio band identity mismatch")
    rows = [row.split() for row in raw.decode("utf-8").splitlines() if row.strip()]
    fps = evidence["sample_rate_hz"]
    first = round(evidence["start_seconds"]*fps)
    end = round(evidence["end_seconds"]*fps)
    if len(rows) < end or any(not row for row in rows[first:end]):
        raise ValueError("studio band coverage incomplete")
    result = {"version": 1, "reference_sha256": evidence["reference_sha256"],
              "bands_sha256": evidence["bands_sha256"], "fps": fps,
              "first_frame": first, "end_frame_exclusive": end,
              "low": [float(row[0]) for row in rows[first:end]],
              "scope": "Recorded studio mix low-band RMS; not live audio detection."}
    OUTPUT.write_text(json.dumps(result, separators=(",", ":"))+"\n", encoding="utf-8")
    print(f"captured {end-first} studio low-band frames")


if __name__ == "__main__":
    main()
