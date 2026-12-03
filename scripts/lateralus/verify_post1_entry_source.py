"""Verify the incoming low contribution at the original retimed clock."""
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def main() -> None:
    data = json.loads((DIR / "post1-entry-source.json").read_bytes())
    evidence = json.loads((DIR / "choreography-postchorus1-handoff-c-components.json").read_bytes())
    score = (DIR / "choreography-snapshot.json").read_bytes()
    if hashlib.sha256(score).hexdigest() != data["reference_sha256"] or evidence["reference_sha256"] != data["reference_sha256"]:
        raise ValueError("reference score identity mismatch")
    for name in ("base", "low"):
        if data["historical_replay_sha256"][name] != evidence["historical_replay_sha256"][name]:
            raise ValueError(f"historical replay identity mismatch: {name}")
    signals = {entry["id"]: np.asarray(entry["values"]) for entry in evidence["signals"]}
    fps = data["fps"]
    first = round(evidence["start_seconds"]*fps)
    count = len(signals["source_clock_shift"])
    times = np.arange(first, first+count)/fps + signals["source_clock_shift"]
    src_first, src_end = data["first_source_frame"], data["end_source_frame_exclusive"]
    source_times = np.arange(src_first, src_end)/fps
    values = np.asarray(data["incoming_low_deltas"])
    if len(values) != len(source_times) or times.min() < source_times[0] or times.max() > source_times[-1]:
        raise ValueError("retimed source coverage mismatch")
    predicted = np.interp(times, source_times, values[:, 0])+1j*np.interp(times, source_times, values[:, 1])
    expected = signals["low_re"]+1j*signals["low_im"]
    error = float(np.max(np.abs(predicted-expected)))
    if error > 1e-12:
        raise ValueError(f"entry low replay mismatch: {error}")
    print(f"Post 1 entry low: {count} frames, maximum error {error:.3g}")


if __name__ == "__main__":
    main()
