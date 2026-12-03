"""Capture hash-bound studio inputs for the intro orbit and crash clock."""
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def main() -> None:
    raw = Path(sys.argv[1]).read_bytes()
    evidence = json.loads((DIR / "choreography-opening-c-components.json").read_bytes())
    if hashlib.sha256(raw).hexdigest() != evidence["source_bands_sha256"]:
        raise ValueError("studio band identity mismatch")
    rows = [[float(x) for x in row.split()] for row in raw.decode("utf-8").splitlines() if row.strip()]
    if len(rows) < 75*60 or any(len(row) < 3 for row in rows[:75*60]):
        raise ValueError("studio band coverage mismatch")
    crash = next(i for i in range(73*60, 75*60) if rows[i][2] > .38 and rows[i][0] > .48 and rows[i][2]-rows[i-3][2] > .12)
    end = sum(1 for i in range(crash) if i/60.0 < crash/60.0-.62)
    result = {"version": 1, "reference_sha256": evidence["reference_sha256"], "bands_sha256": evidence["source_bands_sha256"], "fps": 60, "crash_frame": crash, "first_frame": 0, "end_frame_exclusive": end, "low": [row[0] for row in rows[:end]], "crash_scan_first_frame": 73*60-3, "crash_scan": [[row[0], row[2]] for row in rows[73*60-3:75*60]], "scope": "Recorded studio RMS inputs; crash clock uses full fixed search window."}
    (DIR / "intro-orbit-inputs.json").write_text(json.dumps(result, separators=(",", ":"))+"\n", encoding="utf-8")
    print(f"captured {end} low-band frames; crash frame {crash}")


if __name__ == "__main__":
    main()
