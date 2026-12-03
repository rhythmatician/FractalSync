"""Preserve native known-clock PCM control runs and their source provenance.

No estimator or waveform is implemented here. The Rust example generates the
audio, runs the production pipeline, freezes a calibration convention and
scores predictions. This collector requires identical full scoring coverage
before presenting the two aggregate errors as paired comparisons.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

from compare_cycle_clock_music import array, mapping, read_json, sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "baseline-source", "candidate-source",
                 "baseline-binary", "candidate-binary", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    baseline, candidate = read_json(args.baseline), read_json(args.candidate)
    for key in ("schema", "source_rate", "duration_seconds", "forecast_horizon_seconds",
                "nomination_seconds", "calibration_seconds", "scoring_seconds", "config"):
        if baseline[key] != candidate[key]:
            raise ValueError(f"incompatible control protocols: {key}")
    sources = ["runtime-core/src/cycle_bank.rs", "runtime-core/src/timebase.rs",
               "runtime-core/src/features.rs", "runtime-core/src/controller.rs",
               "runtime-core/examples/cycle_clock_pcm_probe.rs", "Cargo.lock"]
    provenance = {}
    for label, source, binary in (
        ("baseline", args.baseline_source, args.baseline_binary),
        ("candidate", args.candidate_source, args.candidate_binary),
    ):
        provenance[label] = {
            "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip(),
            "source_sha256": {path: sha256(source / path) for path in sources},
            "binary_sha256": sha256(binary),
        }
    cases = []
    traces = []
    for old, new in zip(array(baseline["cases"]), array(candidate["cases"]), strict=True):
        old, new = dict(mapping(old)), dict(mapping(new))
        if old["fixture"] != new["fixture"] or old["opportunities"] != new["opportunities"]:
            raise ValueError("different fixtures or scoring opportunities")
        if not (old["direct"] == new["direct"] == old["opportunities"]):
            raise ValueError("aggregate comparison requires complete identical scoring coverage")
        for label, result in (("baseline", old), ("candidate", new)):
            traces.append({"fixture": result["fixture"], "version": label,
                           "columns": result.pop("trace_columns"), "trace": result.pop("trace")})
        cases.append({"fixture": old["fixture"], "baseline": old, "candidate": new})
    content = (json.dumps(traces, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    companion = args.output.with_suffix(".traces.json.gz")
    companion.write_bytes(gzip.compress(content, mtime=0))
    result = {
        "schema": "cycle-clock-pcm-comparison/1",
        "baseline_version": baseline["cycle_bank_version"], "candidate_version": candidate["cycle_bank_version"],
        "protocol": {key: value for key, value in baseline.items() if key not in ("cases", "cycle_bank_version")},
        "provenance": provenance, "trace_file": companion.name,
        "trace_sha256": sha256(companion), "trace_uncompressed_sha256": hashlib.sha256(content).hexdigest(),
        "cases": cases,
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
