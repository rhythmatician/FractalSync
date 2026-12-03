"""Capture the historically filtered kick signal for bridge seed thump."""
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
    first, end = 289*60, 377*60
    if len(rows) < end:
        raise ValueError("studio feature coverage incomplete")
    body = kick = attack = smoothed = 0.0
    values = []
    for i, row in enumerate(rows[:end]):
        low = float(row[0])
        body += (low-body)*.09
        onset = max(0.0, min(1.0, (low-body-.09)/.62))
        kick = max(onset, kick*.84)
        attack += (kick-attack)*.46
        smoothed += (attack-smoothed)*.46
        if i >= first:
            values.append(smoothed)
    result = {"version": 1, "reference_sha256": evidence["reference_sha256"], "bands_sha256": evidence["source_bands_sha256"], "fps": 60, "first_frame": first, "end_frame_exclusive": end, "bridge_attack": values, "scope": "Recorded studio kick-attack filter state, initialized at start of song."}
    (DIR / "bridge-thump-inputs.json").write_text(json.dumps(result, separators=(",", ":"))+"\n", encoding="utf-8")
    print(f"captured {len(values)} filtered studio attack frames")


if __name__ == "__main__":
    main()
