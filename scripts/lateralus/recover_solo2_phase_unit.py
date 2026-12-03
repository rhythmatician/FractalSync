"""Recover the linear response of the historical Solo 2 phase target."""
import hashlib
import json
from pathlib import Path

from verify_solo2_phase_portable import EVIDENCE, reproduce

ROOT = Path(__file__).resolve().parents[2]
source = EVIDENCE.read_bytes()
data = json.loads(source)
baseline = reproduce(data, 10.0)
edited = reproduce(data, 11.0)
response = (edited - baseline).tolist()
artifact = {
    "version": 1,
    "reference_sha256": data["reference_sha256"],
    "source_sha256": hashlib.sha256(source).hexdigest(),
    "fps": data["fps"],
    "first_frame": data["first_frame"],
    "reference_cycles": 10,
    "unit_response": response,
    "description": "Studio-only extra-cycle response; held at one after this captured interval.",
}
path = ROOT / "docs/research/lateralus/solo2-phase-unit.json"
path.write_text(json.dumps(artifact, separators=(",", ":")), encoding="utf-8")
print(f"Wrote {path}: {len(response)} samples; sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}")
