"""Convert a recorded CycleBank command stream to a bounded Physics replay."""
import argparse
import json
import math
from pathlib import Path


def convert(source: Path, output: Path, recording: str, anchor: list[float]) -> None:
    matches = [row for row in json.loads(source.read_text(encoding="utf8"))
               if row["recording"] == recording]
    if len(matches) != 1 or not matches[0]["physics_inputs"]:
        raise ValueError(f"Expected one nonempty command stream for {recording}")
    ticks = matches[0]["physics_inputs"]
    dt = ticks[0]["dt"]
    if not math.isfinite(dt) or dt <= 0 or any(not math.isclose(row["dt"], dt) for row in ticks):
        raise ValueError("Expected a uniform, positive replay timestep")
    if any(not math.isclose(b["time"] - a["time"], dt, abs_tol=1e-9)
           for a, b in zip(ticks, ticks[1:])):
        raise ValueError("The command stream has missing or overlapping ticks")
    output.write_text(json.dumps({
        "reference": {"dt": dt, "max_speed": 0.15},
        "replay": [{
            "active": [1, 1],
            "gains": [0, 0],
            "samples": [{"position": anchor, "phases": row["phases"], "gains": row["gains"]}
                        for row in ticks],
        }],
    }), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--recording", required=True)
    parser.add_argument("--anchor", type=float, nargs=2, default=[-0.7569, 0.1439])
    args = parser.parse_args()
    convert(args.source, args.output, args.recording, args.anchor)
