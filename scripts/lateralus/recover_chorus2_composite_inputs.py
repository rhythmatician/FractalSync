"""Capture bound studio diagnostics for Chorus 2 composite and exit."""
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def main() -> None:
    source = Path(sys.argv[1])
    evidence = json.loads((DIR / "choreography-chorus2-c-components.json").read_bytes())
    names = ("base", "radial", "cymbal", "default")
    paths = {name: source / f"opening-recovery-{name}.json" for name in names}
    paths["bands"] = source / "lateralus-full-bands-guitar.txt"
    raw = {name: path.read_bytes() for name, path in paths.items()}
    for name in names:
        if hashlib.sha256(raw[name]).hexdigest() != evidence["historical_replay_sha256"][name]:
            raise ValueError(f"historical replay identity mismatch: {name}")
    if hashlib.sha256(raw["bands"]).hexdigest() != evidence["source_bands_sha256"]:
        raise ValueError("studio band identity mismatch")
    runs = {name: json.loads(raw[name])["frames"] for name in names}
    bands = [row.split() for row in raw["bands"].decode("utf-8").splitlines() if row.strip()]
    first, exit_start, end = 13862, 14876, 14918
    if len(bands) < end or any(len(run) < end for run in runs.values()):
        raise ValueError("studio source coverage mismatch")
    body, samples = 0.0, []
    for i, row in enumerate(bands[:end]):
        low = float(row[0])
        body += (low-body)*.09
        if i >= first:
            entry = {"low": low, "low_smoothed": body}
            for name in names:
                entry[name] = runs[name][i][:2]
            samples.append(entry)
    result = {"version": 1, "reference_sha256": evidence["reference_sha256"], "bands_sha256": evidence["source_bands_sha256"], "historical_replay_sha256": {name: evidence["historical_replay_sha256"][name] for name in names}, "fps": 60, "first_frame": first, "exit_first_frame": exit_start, "end_frame_exclusive": end, "samples": samples, "scope": "Recorded studio band state and diagnostics, not live detection."}
    (DIR / "chorus2-composite-inputs.json").write_text(json.dumps(result, separators=(",", ":"))+"\n", encoding="utf-8")
    print(f"captured {exit_start-first} Chorus 2 and {end-exit_start} handoff frames")


if __name__ == "__main__":
    main()
