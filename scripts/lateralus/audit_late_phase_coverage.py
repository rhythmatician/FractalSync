"""Check recovered phase traces against every frame in the approved score."""

import hashlib
import json
from pathlib import Path
import math


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs/research/lateralus"
SCORE = DATA / "choreography-snapshot.json"
SOURCES = [
    ("early-phase-components", "first_frame", "phase"),
    ("bridge-phase-components", "first_frame", "phase"),
    ("swing-phase-components", "first_frame", "phase"),
    ("human-palette-score", "phase_first_frame", "phase"),
    ("human-palette-score", "fill_phase_first_frame", "fill_phase"),
    ("solo2-phase-components", "first_frame", "phase"),
    ("finale-phase-components", "first_frame", "phase"),
    ("pinch-outro-phase-components", "first_frame", "phase"),
]


def main() -> None:
    score_bytes = SCORE.read_bytes()
    score = json.loads(score_bytes)
    digest = hashlib.sha256(score_bytes).hexdigest()
    first = 0
    frames = score["frames"]
    counts = [0] * (len(frames) - first)
    spans = []
    maximum = 0.0
    for name, offset_key, values_key in SOURCES:
        path = DATA / (name + ".json")
        asset_bytes = path.read_bytes()
        asset = json.loads(asset_bytes)
        if asset["reference_sha256"] != digest or asset["fps"] != score["fps"]:
            raise ValueError(f"{name}: reference or frame rate mismatch")
        start = asset[offset_key]
        values = asset[values_key]
        errors = []
        for index, value in enumerate(values, start):
            if index < first or index >= len(frames):
                raise ValueError(f"{name}: frame {index} outside audit")
            counts[index - first] += 1
            errors.append(abs(value - frames[index][5]))
        error = max(errors, default=0.0)
        if error > 1e-12:
            raise ValueError(f"{name}: mismatch {error}")
        maximum = max(maximum, error)
        spans.append({"source": path.name, "field": values_key,
                      "sha256": hashlib.sha256(asset_bytes).hexdigest(),
                      "first_frame": start, "end_frame_exclusive": start + len(values),
                      "max_absolute_error": error})
    gaps = [first + i for i, count in enumerate(counts) if count == 0]
    result = {"reference_sha256": digest, "fps": score["fps"],
              "first_frame": first, "end_frame_exclusive": len(frames),
              "uncovered_frames": gaps, "overlapping_frames": sum(c > 1 for c in counts),
              "max_absolute_error": maximum, "spans": spans,
              "scope": "Stored phase only. Early generator baseline is reconstructed from studio bands and original controls; its handoff warp and chorus sweeps are recovered historical operations. Browser palette overlays and the offline deep-zoom render are separate. Studio audio and fixed future-cue dependencies are not causal live inference."}
    if gaps:
        raise ValueError(f"uncovered frames: {gaps}")
    early = json.loads((DATA / "early-phase-components.json").read_bytes())
    reconstructed_generator = json.loads((DATA / "early-generator-phase.json").read_bytes())
    if early["generator_sha256"] != reconstructed_generator["generator_sha256"]:
        raise ValueError("early generator evidence does not identify the same original score")
    if len(early["generator_phase"]) != len(reconstructed_generator["generator_phase"]):
        raise ValueError("early generator phase length mismatch")
    generator_error = max(abs(a-b) for a,b in zip(early["generator_phase"], reconstructed_generator["generator_phase"]))
    if generator_error > 1e-12:
        raise ValueError(f"early generator replay mismatch: {generator_error}")
    def ease(x: float) -> float:
        u = min(1.0, max(0.0, x))
        return u**4 * (35 + u * (-84 + u * (70 - 20*u)))
    source = reconstructed_generator["generator_phase"]
    early_error = 0.0
    for i, expected in enumerate(early["phase"]):
        t = i / score["fps"]
        value = source[i]
        if 166.2 <= t < 170.8:
            clock = (t-ease((t-166.2)/4.6))*score["fps"]
            lower = math.floor(clock)
            frac = clock-lower
            value = source[lower]*(1-frac)+source[lower+1]*frac
        for sweep in early["chorus_sweeps"]:
            value += sweep["cycles"] * ease((t-sweep["start"])/(sweep["end"]-sweep["start"]))
        early_error = max(early_error, abs(value-expected))
    if early_error > 1e-12:
        raise ValueError(f"early operation replay mismatch: {early_error}")
    result["early_operation_replay"] = {"max_error": early_error,
                                         "generator_reconstruction_max_error": generator_error,
                                         "generator_source": "early-generator-phase.json"}
    (DATA / "palette-phase-evidence-coverage.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("first_frame", "end_frame_exclusive", "uncovered_frames", "overlapping_frames", "max_absolute_error")}))


if __name__ == "__main__":
    main()
