#!/usr/bin/env python3
"""Exploratory whole-recording extension of the frozen mixed-rhythm protocol.

The scope extension was chosen after inspecting the four predeclared native
contexts. This is not held-out validation. Frozen model, fixture and runner
producers are hash-checked and reused without fitting or selection changes.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np
import scipy

from mixed_rhythm_models import ModelConfig
from run_mixed_rhythm_research import (
    compact_entry, file_hash, run_one, source_hashes, write_json,
)


EXPECTED_PROTOCOL_SHA256 = "88aa942dac243280d5ebd86bf49191ab40eee3f0f25e83a67c5a2cf5db892ff2"
SCOPE = (
    "Exploratory full-recording scope extension decided after the four predeclared "
    "native-context outcomes were inspected. No fitting or selection parameters "
    "changed. This is not held-out validation and does not replace the frozen primary matrix."
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path,
                        default=Path(__file__).with_name("mixed-rhythm-protocol.json"))
    parser.add_argument("--native-evidence", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    args = parser.parse_args()
    if file_hash(args.protocol) != EXPECTED_PROTOCOL_SHA256:
        raise ValueError("Unexpected frozen protocol")
    protocol = json.loads(args.protocol.read_text())
    hashes = source_hashes()
    for name, digest in hashes.items():
        if digest != protocol["source_sha256"][name]:
            raise ValueError(f"Frozen producer changed: {name}")
    evidence_hash = file_hash(args.native_evidence)
    if evidence_hash != protocol["native_evidence_sha256"]:
        raise ValueError("Native evidence differs from frozen protocol")
    config = ModelConfig()
    if json.loads(json.dumps(asdict(config))) != protocol["config"]:
        raise ValueError("Default configuration differs from frozen protocol")
    with np.load(args.native_evidence, allow_pickle=False) as data:
        if str(data["schema"]) != "schism-native-band-evidence/1":
            raise ValueError("Unexpected native evidence schema")
        times = np.asarray(data["time_seconds"], dtype=np.float64).copy()
        bands = np.asarray(data["band_envelopes"], dtype=np.float64).copy()
        epochs = np.asarray(data["stream_epoch"])
        audio_hash, wheel_hash = str(data["source_sha256"]), str(data["wheel_sha256"])
    if bands.shape != (len(times), 6) or len(np.unique(epochs)) != 1:
        raise ValueError("Expected six raw native bands in one uninterrupted epoch")
    args.output_directory.mkdir(parents=True, exist_ok=True)
    index_path = args.output_directory / "index.json"
    if index_path.exists():
        raise ValueError("Use a fresh output directory to preserve earlier results")
    snapshots = args.output_directory / "source-snapshot"
    snapshots.mkdir()
    for name, digest in hashes.items():
        content = Path(__file__).with_name(name).read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"Producer changed during snapshot: {name}")
        (snapshots / name).write_bytes(content)
    driver_name = Path(__file__).name
    driver_hash = file_hash(Path(__file__))
    (snapshots / driver_name).write_bytes(Path(__file__).read_bytes())
    (args.output_directory / "frozen-protocol.json").write_bytes(args.protocol.read_bytes())
    context = [float(times[0]), float(np.nextafter(times[-1], np.inf))]
    metadata = {
        "kind": "native_recording_probe", "evaluation_scope": SCOPE,
        "scope_extension_decided_after_predeclared_context_outcomes": True,
        "fitting_and_selection_parameters_unchanged": True,
        "held_out_validation": False, "primary_frozen_matrix_member": False,
        "context_seconds": context, "context_interval": "left-inclusive, right-exclusive",
        "native_tick_row_range": [0, len(times)],
        "first_tick_seconds": float(times[0]), "last_tick_seconds": float(times[-1]),
        "evidence_sha256": evidence_hash, "source_audio_sha256": audio_hash,
        "native_wheel_sha256": wheel_hash, "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
        "driver_sha256": driver_hash,
        "input": "All six raw native band_envelopes at all canonical ticks; no external preprocessing or supplied musical rates",
        "independence": "One previously inspected recording; overlapping training windows are not independent replicates",
        "labels_used_for_fitting": False, "absolute_timestamps_retained": True,
    }
    index = {
        "schema": "mixed-rhythm-research-index/1",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": hashes, "config": asdict(config),
        "source_snapshots": {name: f"source-snapshot/{name}" for name in hashes},
        "driver_sha256": driver_hash, "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
        "evaluation_scope": SCOPE, "metadata": metadata,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__},
        "thread_environment": {name: os.environ.get(name) for name in
                               ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
        "experiments": [], "status": "running",
    }
    write_json(index_path, index)
    print(json.dumps({"event": "starting", "name": "native_full_recording",
                      "ticks": len(times), "evaluation_scope": SCOPE}), flush=True)
    output = run_one("native_full_recording", times, bands, metadata, config, hashes)
    filename = "native_full_recording.json"
    write_json(args.output_directory / filename, output)
    index["experiments"].append(compact_entry(output, filename))
    end_hashes = source_hashes()
    index["source_sha256_at_end"] = end_hashes
    index["producer_sources_unchanged_during_run"] = hashes == end_hashes
    index["finished_utc"] = datetime.now(timezone.utc).isoformat()
    index["status"] = output["status"] if hashes == end_hashes else "producer_source_changed_during_run"
    write_json(index_path, index)
    print(json.dumps({"event": "completed", "status": index["status"],
                      "elapsed_seconds": output["elapsed_seconds"],
                      "index": str(index_path.resolve())}), flush=True)
    if index["status"] != "completed":
        sys.exit(1)


if __name__ == "__main__":
    main()
