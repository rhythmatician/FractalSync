#!/usr/bin/env python3
"""Preserve records emitted by the canonical Rust research tests for #343.

This is offline report orchestration only. It performs no timing estimation,
signal processing, fitting or model evaluation. Large traces are retained in
deterministic gzip JSONL companions; the summary records reference their rows.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import platform
import subprocess


ROOT = Path(__file__).resolve().parents[2]
SPECS = {
    "phase_calibration": (
        "CYCLE_PHASE_CALIBRATION_RESULT ",
        69,
        "cycle-phase-calibration-results",
        ["runtime-core/src/cycle_bank.rs", "runtime-core/tests/support/cycle_phase_calibration.rs"],
    ),
    "measurement_v3": (
        "CYCLE_MEASUREMENT_RESULT ",
        24,
        "cycle-measurement-v3-results",
        ["runtime-core/src/cycle_bank.rs", "runtime-core/tests/support/cycle_measurement_probe.rs"],
    ),
    "measurement": (
        "CYCLE_MEASUREMENT_RESULT ",
        24,
        "cycle-measurement-probe-results",
        ["runtime-core/src/cycle_bank.rs", "runtime-core/tests/support/cycle_measurement_probe.rs"],
    ),
    "joint": (
        "JOINT_CLOCK_RESULT ",
        9,
        "joint-cycle-clock-results",
        ["runtime-core/src/cycle_bank.rs", "runtime-core/tests/test_joint_cycle_clock.rs",
         "runtime-core/tests/support/joint_cycle_clock.rs", "runtime-core/tests/support/phase_structure.rs"],
    ),
    "robustness": (
        "CLOCK_ROBUSTNESS_RESULT ",
        22,
        "cycle-clock-robustness-results",
        ["runtime-core/src/cycle_bank.rs", "runtime-core/tests/test_cycle_clock_robustness.rs",
         "runtime-core/tests/support/clock_followup_fixtures.rs",
         "runtime-core/tests/support/clock_acquisition.rs", "runtime-core/tests/support/shape_clock.rs",
         "runtime-core/tests/support/joint_cycle_clock.rs", "runtime-core/tests/support/phase_structure.rs"],
    ),
    "acquisition": (
        "CLOCK_ACQUISITION_RESULT ",
        18,
        "cycle-clock-acquisition-results",
        ["runtime-core/tests/test_clock_acquisition.rs", "runtime-core/tests/support/clock_acquisition.rs",
         "runtime-core/tests/support/joint_cycle_clock.rs"],
    ),
    "shape_ablation": (
        "SHAPE_ABLATION_RESULT ",
        35,
        "cycle-clock-shape-ablation-results",
        ["runtime-core/tests/test_shape_clock.rs", "runtime-core/tests/support/shape_clock.rs",
         "runtime-core/tests/support/joint_cycle_clock.rs"],
    ),
    "shape_consensus": (
        "SHAPE_CONSENSUS_RESULT ",
        18,
        "cycle-clock-consensus-results",
        ["runtime-core/tests/test_shape_clock.rs", "runtime-core/tests/support/shape_clock.rs",
         "runtime-core/tests/support/joint_cycle_clock.rs"],
    ),
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def collect(kind: str, log: Path, command: str) -> Path:
    prefix, expected, stem, sources = SPECS[kind]
    data = log.read_bytes()
    text = data.decode("utf-8")
    if "test result: FAILED" in text or "test result: ok." not in text:
        raise ValueError("The log must contain completed, passing Rust tests.")
    records = [json.loads(line[len(prefix):]) for line in text.splitlines() if line.startswith(prefix)]
    if len(records) != expected:
        raise ValueError(f"Expected {expected} {kind} records, found {len(records)}")
    records.sort(key=lambda r: (
        r.get("kind", "joint"), r.get("fixture", r.get("waveform", r.get("case", ""))),
        r.get("nominal_hz", 0.0), r.get("scale_center_hz", r.get("center_hz", 0.0)), r.get("q_cycles", 0.0),
        r.get("true_modulation_hz", r.get("true_drift_hz", 0.0)),
        r.get("causal_center", False), r.get("phase_correction_gain", 0.0), r.get("method", ""),
        r.get("frequency_ratio", 1.0), r.get("modulation_period_cycles", 0.0),
        r.get("rate_amplitude_fraction", 0.0),
    ))
    traces: list[dict] = []
    for record_id, record in enumerate(records):
        record["record_id"] = record_id
        if "trace_12_to_15_2_seconds" in record:
            trace = record.pop("trace_12_to_15_2_seconds")
            record["trace_record"] = len(traces)
            traces.append({"record_id": record_id, "rows": trace})
        for method in record.get("methods", []):
            if "trace" in method:
                trace = method.pop("trace")
                method["trace_record"] = len(traces)
                traces.append({"record_id": record_id, "fixture": record["fixture"],
                               "method": method["method"], "columns": method["trace_columns"], "rows": trace})
    trace_bytes = ("\n".join(json.dumps(t, separators=(",", ":"), allow_nan=False) for t in traces) + "\n").encode()
    archive = gzip.compress(trace_bytes, mtime=0)
    out_dir = ROOT / "formal/checks"
    trace_path = out_dir / (stem + ".traces.jsonl.gz")
    trace_path.write_bytes(archive)
    sources = [*sources, "runtime-core/src/controller.rs", "Cargo.lock"]
    result = {
        "schema": "cycle-clock-research-collection/1",
        "experiment": kind,
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_state": "Source hashes identify the tested worktree, including any uncommitted research files.",
        "source_sha256": {p: digest((ROOT / p).read_bytes()) for p in sources},
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "host": platform.platform(),
        "command": command,
        "log_sha256": digest(data),
        "trace_file": trace_path.name,
        "trace_sha256": digest(archive),
        "trace_records": len(traces),
        "records": records,
    }
    output = out_dir / (stem + ".json")
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=SPECS)
    parser.add_argument("log", type=Path)
    parser.add_argument("--command", required=True, help="Exact Rust command that produced this log")
    args = parser.parse_args()
    print(collect(args.kind, args.log, args.command))


if __name__ == "__main__":
    main()
