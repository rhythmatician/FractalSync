"""Recover the studio intro radial response through its real-axis landing."""
import hashlib
import json
from pathlib import Path
from verify_intro_orbit_portable import seed

ROOT = Path(__file__).resolve().parents[2]
directory = ROOT / "docs/research/lateralus"
names = ["intro-orbit-inputs.json", "intro-swell-inputs.json"]
raw = [(directory / name).read_bytes() for name in names]
orbit, swell = [json.loads(data) for data in raw]
if orbit["reference_sha256"] != swell["reference_sha256"] or orbit["bands_sha256"] != swell["bands_sha256"] or orbit["end_frame_exclusive"] != swell["first_frame"]:
    raise ValueError("Intro and swell evidence do not match")
fps = orbit["fps"]
crash = orbit["crash_frame"] / fps
values = []
for i, low in enumerate(orbit["low"]):
    delta = seed(i / fps, low, crash, .19) - seed(i / fps, low, crash, 0.0)
    values.append([delta.real, delta.imag])
values.extend(row["delta"] for row in swell["samples"])
artifact = {"version":1,"reference_sha256":orbit["reference_sha256"],"source_sha256":{name:hashlib.sha256(data).hexdigest() for name,data in zip(names,raw,strict=True)},"fps":fps,"first_frame":0,"reference_gain":.19,"contribution":values,"scope":"Recorded studio low-band radial response through intro and swell landing; excludes separate chorus radial response."}
path = directory / "intro-seed-radial.json"
path.write_text(json.dumps(artifact,separators=(",",":"))+"\n",encoding="utf-8")
print(f"{len(values)} frames; sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}")
