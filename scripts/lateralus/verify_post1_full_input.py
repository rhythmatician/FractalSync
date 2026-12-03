"""Check Post 1 low counterfactual with all other original sources enabled."""
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def main() -> None:
    full = json.loads((DIR / "post1-full-input.json").read_bytes())
    isolated = json.loads((DIR / "post1-entry-source.json").read_bytes())
    evidence = json.loads((DIR / "choreography-postchorus1-handoff-c-components.json").read_bytes())
    score = (DIR / "choreography-snapshot.json").read_bytes()
    if hashlib.sha256(score).hexdigest() != full["reference_sha256"] or full["reference_sha256"] != isolated["reference_sha256"]:
        raise ValueError("reference score identity mismatch")
    if full["default_replay_sha256"] != evidence["historical_replay_sha256"]["default"]:
        raise ValueError("historical default identity mismatch")
    keys = ("fps", "first_source_frame", "end_source_frame_exclusive")
    if any(full[key] != isolated[key] for key in keys):
        raise ValueError("source clock mismatch")
    actual = np.asarray(full["full_composite_low_deltas"])
    separate = np.asarray(isolated["incoming_low_deltas"])
    if actual.shape != separate.shape or actual.shape != (full["end_source_frame_exclusive"]-full["first_source_frame"], 2):
        raise ValueError("source-frame coverage mismatch")
    source_error = float(np.max(np.abs(actual-separate)))
    signals = {entry["id"]: np.asarray(entry["values"]) for entry in evidence["signals"]}
    fps = full["fps"]
    first_output = round(evidence["start_seconds"]*fps)
    times = np.arange(first_output, first_output+len(signals["source_clock_shift"]))/fps+signals["source_clock_shift"]
    source_times = np.arange(full["first_source_frame"], full["end_source_frame_exclusive"])/fps
    predicted = np.interp(times, source_times, actual[:, 0])+1j*np.interp(times, source_times, actual[:, 1])
    expected = signals["low_re"]+1j*signals["low_im"]
    output_error = float(np.max(np.abs(predicted-expected)))
    if max(source_error, output_error) > 1e-12:
        raise ValueError(f"full-composite counterfactual mismatch: {source_error}, {output_error}")
    print(f"Post 1 full composite: {len(actual)} source frames error {source_error:.3g}; {len(times)} retimed frames error {output_error:.3g}")


if __name__ == "__main__":
    main()
