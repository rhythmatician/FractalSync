"""Capture the SHA-bound intro radial counterfactual at the swell."""
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def main() -> None:
    source = Path(sys.argv[1])
    evidence = json.loads((DIR / "choreography-opening-c-components.json").read_bytes())
    paths = {name: source / f"opening-recovery-{name}.json" for name in ("base", "radial")}
    paths["bands"] = source / "lateralus-full-bands-guitar.txt"
    raw = {name: path.read_bytes() for name, path in paths.items()}
    for name in ("base", "radial"):
        if hashlib.sha256(raw[name]).hexdigest() != evidence["historical_replay_sha256"][name]:
            raise ValueError(f"historical replay identity mismatch: {name}")
    if hashlib.sha256(raw["bands"]).hexdigest() != evidence["source_bands_sha256"]:
        raise ValueError("studio feature identity mismatch")
    base, radial = (json.loads(raw[name])["frames"] for name in ("base", "radial"))
    bands = [row.split() for row in raw["bands"].decode("utf-8").splitlines() if row.strip()]
    first, end = 4389, 4405
    samples = [{"low": float(bands[i][0]), "delta": [radial[i][j]-base[i][j] for j in (0, 1)]} for i in range(first, end)]
    output = {"version": 1, "reference_sha256": evidence["reference_sha256"], "bands_sha256": evidence["source_bands_sha256"], "historical_replay_sha256": {name: evidence["historical_replay_sha256"][name] for name in ("base", "radial")}, "fps": 60, "first_frame": first, "end_frame_exclusive": end, "samples": samples, "scope": "Recorded studio radial counterfactual; ends before chorus radial response begins."}
    (DIR / "intro-swell-inputs.json").write_text(json.dumps(output, separators=(",", ":"))+"\n", encoding="utf-8")
    print(f"captured {end-first} diagnostic frames")


if __name__ == "__main__":
    main()
