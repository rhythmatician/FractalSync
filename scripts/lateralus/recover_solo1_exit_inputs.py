"""Capture original Solo 1-to-Post 2 source counterfactuals."""
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def main() -> None:
    root = Path(sys.argv[1])
    evidence = json.loads((DIR / "choreography-postchorus2-full-c-components.json").read_bytes())
    names = ("base", "cyan", "magenta", "radial")
    paths = {name: root / f"post2-recovery-{name}.json" for name in names}
    paths["bands"] = root / "lateralus-full-bands-guitar.txt"
    raw = {name: path.read_bytes() for name, path in paths.items()}
    for name in names:
        if hashlib.sha256(raw[name]).hexdigest() != evidence["historical_replay_sha256"][name]:
            raise ValueError(f"historical replay identity mismatch: {name}")
    if hashlib.sha256(raw["bands"]).hexdigest() != evidence["source_bands_sha256"]:
        raise ValueError("studio band identity mismatch")
    runs = {name: json.loads(raw[name])["frames"] for name in names}
    rows = [row.split() for row in raw["bands"].decode("utf-8").splitlines() if row.strip()]
    first, end = 16303, 16345
    samples = []
    for i in range(first, end):
        row = {"low": float(rows[i][0]), "high": float(rows[i][2])}
        row["deltas"] = {name: [runs[name][i][j]-runs["base"][i][j] for j in (0, 1)] for name in names if name != "base"}
        samples.append(row)
    result = {"version": 1, "reference_sha256": evidence["reference_sha256"], "bands_sha256": evidence["source_bands_sha256"], "historical_replay_sha256": {name: evidence["historical_replay_sha256"][name] for name in names}, "fps": 60, "first_frame": first, "end_frame_exclusive": end, "samples": samples, "scope": "Original generator diagnostics before later Post 2 studio edits."}
    (DIR / "solo1-exit-inputs.json").write_text(json.dumps(result, separators=(",", ":"))+"\n", encoding="utf-8")
    print(f"captured {end-first} Solo 1 exit source frames")


if __name__ == "__main__":
    main()
