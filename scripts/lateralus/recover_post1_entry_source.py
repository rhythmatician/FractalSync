"""Capture hash-bound source-frame deltas for the retimed Post 1 entry."""
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def main() -> None:
    source = Path(sys.argv[1])
    evidence = json.loads((DIR / "choreography-postchorus1-handoff-c-components.json").read_bytes())
    raw = {name: (source / f"post1-recovery-{name}.json").read_bytes() for name in ("base", "low")}
    for name, value in raw.items():
        if hashlib.sha256(value).hexdigest() != evidence["historical_replay_sha256"][name]:
            raise ValueError(f"historical replay identity mismatch: {name}")
    base, low = (json.loads(raw[name])["frames"] for name in ("base", "low"))
    first, end = 10139, 10190
    if len(base) < end or len(low) < end:
        raise ValueError("historical source coverage mismatch")
    values = [[low[i][j]-base[i][j] for j in (0, 1)] for i in range(first, end)]
    result = {"version": 1, "reference_sha256": evidence["reference_sha256"], "historical_replay_sha256": {name: evidence["historical_replay_sha256"][name] for name in ("base", "low")}, "fps": evidence["sample_rate_hz"], "first_source_frame": first, "end_source_frame_exclusive": end, "incoming_low_deltas": values, "scope": "Original studio source-frame counterfactuals; not live detection."}
    (DIR / "post1-entry-source.json").write_text(json.dumps(result, separators=(",", ":"))+"\n", encoding="utf-8")
    print(f"captured {len(values)} incoming diagnostic source frames")


if __name__ == "__main__":
    main()
