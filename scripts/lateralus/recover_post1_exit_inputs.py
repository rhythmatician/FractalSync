"""Capture verified studio inputs for the Post 1 to Verse 2 handoff."""
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/research/lateralus/choreography-postchorus1-handoff-c-components.json"
OUTPUT = ROOT / "docs/research/lateralus/post1-exit-inputs.json"


def main() -> None:
    source = Path(sys.argv[1])
    evidence = json.loads(EVIDENCE.read_bytes())
    paths = {"default": source / "post1-recovery-default.json", "base": source / "post1-recovery-base.json", "bands": source / "lateralus-full-bands-guitar.txt"}
    raw = {name: path.read_bytes() for name, path in paths.items()}
    for name in ("default", "base"):
        if hashlib.sha256(raw[name]).hexdigest() != evidence["historical_replay_sha256"][name]:
            raise ValueError(f"historical replay identity mismatch: {name}")
    if hashlib.sha256(raw["bands"]).hexdigest() != evidence["source_bands_sha256"]:
        raise ValueError("studio band identity mismatch")
    original = json.loads(raw["default"])["frames"]
    base = json.loads(raw["base"])["frames"]
    bands = [row.split() for row in raw["bands"].decode("utf-8").splitlines() if row.strip()]
    first, end = 10721, 10763
    rows = [{"low": float(bands[i][0]), "delta": [original[i][j]-base[i][j] for j in (0, 1)]} for i in range(first, end)]
    result = {"version": 1, "reference_sha256": evidence["reference_sha256"], "bands_sha256": evidence["source_bands_sha256"], "historical_replay_sha256": {k: evidence["historical_replay_sha256"][k] for k in ("default", "base")}, "fps": 60, "first_frame": first, "end_frame_exclusive": end, "samples": rows, "scope": "Recorded studio low input and diagnostic difference; not live detection."}
    OUTPUT.write_text(json.dumps(result, separators=(",", ":"))+"\n", encoding="utf-8")
    print(f"captured {end-first} diagnostic frames")


if __name__ == "__main__":
    main()
