"""Capture full-composite Post 1 gain counterfactual for portable audit."""
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def main() -> None:
    source = Path(sys.argv[1])
    original = json.loads((DIR / "choreography-postchorus1-handoff-c-components.json").read_bytes())
    raw_default = (source / "post1-current-default-recovery.json").read_bytes()
    raw_off = (source / "post1-current-off-recovery.json").read_bytes()
    if digest(raw_default) != original["historical_replay_sha256"]["default"]:
        raise ValueError("historical default identity mismatch")
    before, off = json.loads(raw_default)["frames"], json.loads(raw_off)["frames"]
    first, end = 10139, 10190
    values = [[before[i][j]-off[i][j] for j in (0, 1)] for i in range(first, end)]
    exe = ROOT / "target/release/examples/rehearse_lateralus_full.exe"
    generator = ROOT / "runtime-core/examples/rehearse_lateralus_full.rs"
    result = {"version": 1, "reference_sha256": original["reference_sha256"], "default_replay_sha256": digest(raw_default), "low_disabled_replay_sha256": digest(raw_off), "generator_executable_sha256": digest(exe.read_bytes()), "generator_source_sha256": digest(generator.read_bytes()), "fps": 60, "first_source_frame": first, "end_source_frame_exclusive": end, "full_composite_low_deltas": values, "scope": "Original studio default replay versus only Post 1 low disabled; recorded counterfactual, not live audio."}
    (DIR / "post1-full-input.json").write_text(json.dumps(result, separators=(",", ":"))+"\n", encoding="utf-8")
    print(f"captured {len(values)} full-composite diagnostic source frames")


if __name__ == "__main__":
    main()
