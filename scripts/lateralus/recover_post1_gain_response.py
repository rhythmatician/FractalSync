"""Recover Post 1 low-band contribution through both original handoffs."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
directory = ROOT / "docs/research/lateralus"
names = ["choreography-postchorus1-handoff-c-components.json", "post1-orbit-inputs.json", "post1-exit-inputs.json"]
raw = [(directory / name).read_bytes() for name in names]
entry, stable, exit_data = [json.loads(data) for data in raw]
if len({part["reference_sha256"] for part in (entry, stable, exit_data)}) != 1:
    raise ValueError("Reference identity mismatch")
signals = {item["id"]: item["values"] for item in entry["signals"]}
first = round(entry["start_seconds"] * 60)
if first + len(signals["low_re"]) != stable["first_frame"] or stable["end_frame_exclusive"] != exit_data["first_frame"]:
    raise ValueError("Source handoff coverage is not contiguous")
values = [[x, y] for x, y in zip(signals["low_re"], signals["low_im"], strict=True)]
for i, low in enumerate(stable["low"]):
    t = (stable["first_frame"] + i) / 60
    angle = .8 * (t - 168.97)
    values.append([.09 * low * math.cos(angle), .09 * low * math.sin(angle)])
values.extend(row["delta"] for row in exit_data["samples"])
artifact = {"version": 1, "reference_sha256": entry["reference_sha256"], "source_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in zip(names, raw, strict=True)}, "fps": 60, "first_frame": first, "reference_gain": .09, "contribution": values, "scope": "Recorded studio low-band contribution; original retimed entry and Verse 2 handoff."}
path = directory / "post1-gain-response.json"
path.write_text(json.dumps(artifact, separators=(",", ":")) + "\n", encoding="utf-8")
print(f"{len(values)} frames; sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}")
