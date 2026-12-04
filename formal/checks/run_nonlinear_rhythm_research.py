#!/usr/bin/env python3
"""Run frozen nonlinear-rhythm forecasts with explicit input/provenance receipts.

Synthetic truth is archived under truth__ names but is never passed to replay.
The runner preserves replay decisions and summaries without recomputing them.
All successful, failed, or interrupted experiments remain in a fresh output
directory. This is standalone research, outside runtime and training imports.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
import traceback

import numpy as np
import scipy

from mixed_rhythm_fixtures import FloatArray, JsonValue, MixedFixture
from mixed_rhythm_models import hop_count, validate_observations
from nonlinear_rhythm_fixtures import FIXTURE_NAMES, make_fixture
from nonlinear_rhythm_models import Config, replay


PRODUCERS = (
    "nonlinear_rhythm_fixtures.py", "nonlinear_rhythm_models.py", "run_nonlinear_rhythm_research.py",
    "mixed_rhythm_fixtures.py", "mixed_rhythm_models.py",
)
NATIVE_CONTEXTS = ((20.0, 44.0), (352.0, 376.0), (368.0, 392.0), (380.0, 404.0))


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes() -> dict[str, str]:
    return {name: file_hash(Path(__file__).with_name(name)) for name in PRODUCERS}


def canonical_json(value: dict) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def config_record(config: Config) -> dict:
    return json.loads(canonical_json(asdict(config)))


def array_record(array: np.ndarray) -> dict:
    return {"shape": list(array.shape), "dtype": str(array.dtype),
            "sha256": hashlib.sha256(array.tobytes(order="C")).hexdigest()}


def sanitized_json(value: JsonValue, path: str = "$") -> tuple[JsonValue, list[dict[str, str]]]:
    """Keep nonfinite diagnostics as explicit nulls with their location and sign."""
    failures = []
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            converted, found = sanitized_json(item, f"{path}.{key}")
            result[str(key)] = converted
            failures.extend(found)
        return result, failures
    if isinstance(value, (list, tuple)):
        items = []
        for index, item in enumerate(value):
            converted, found = sanitized_json(item, f"{path}[{index}]")
            items.append(converted)
            failures.extend(found)
        return items, failures
    if isinstance(value, float) and not math.isfinite(value):
        return None, [{"path": path, "value": repr(value)}]
    return value, failures


def write_json(path: Path, value: dict, *, update: bool = False) -> None:
    if path.exists() and not update:
        raise FileExistsError(f"Preserving existing artifact: {path}")
    converted, failures = sanitized_json(value)
    if failures:
        assert isinstance(converted, dict)
        converted["nonfinite_fields_preserved_as_null"] = failures
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("x") as handle:
        handle.write(json.dumps(converted, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def validate_protocol(
    protocol: dict, config: Config, hashes: dict[str, str], seeds: list[int], names: list[str],
    seconds: float, native_digest: str | None, development_smoke: bool,
) -> None:
    if protocol.get("schema") != "nonlinear-rhythm-frozen-protocol/1":
        raise ValueError("Unsupported frozen protocol schema")
    if protocol.get("config") != config_record(config):
        raise ValueError("Configuration differs from frozen protocol")
    if set(protocol.get("fixtures", [])) != set(FIXTURE_NAMES) or len(protocol["fixtures"]) != len(FIXTURE_NAMES):
        raise ValueError("Frozen fixture menu must contain exactly the sixteen approved names")
    for name, digest in hashes.items():
        if protocol.get("source_sha256", {}).get(name) != digest:
            raise ValueError(f"Producer/dependency differs from frozen protocol: {name}")
    allowed_development = protocol.get("development_seeds", [])
    allowed_heldout = protocol.get("held_out_seeds", [])
    if allowed_development != [43] or allowed_heldout != [401, 503, 607]:
        raise ValueError("Unexpected development or held-out seed declaration")
    allowed = allowed_development if development_smoke else allowed_development + allowed_heldout
    if any(seed not in allowed for seed in seeds):
        raise ValueError("Requested seed is outside the declared run scope")
    if any(name not in protocol["fixtures"] for name in names):
        raise ValueError("Requested fixture is outside the frozen menu")
    if protocol.get("fixture_seconds") != 48.0 or seconds != protocol["fixture_seconds"]:
        raise ValueError("Synthetic duration differs from the frozen 48-second design")
    if native_digest is not None and native_digest != protocol.get("native_evidence_sha256"):
        raise ValueError("Native evidence differs from frozen input hash")


def selected_origins(
    times: FloatArray, observations: FloatArray, config: Config,
    requested: list[int] | None, maximum: int | None,
) -> list[int] | None:
    if requested is None and maximum is None:
        return None
    dt = validate_observations(times, observations)
    train = hop_count(config.train_seconds, dt)
    horizon = hop_count(config.horizon_seconds, dt)
    stride = hop_count(config.stride_seconds, dt)
    if requested is not None:
        if sorted(set(requested)) != requested:
            raise ValueError("Explicit origins must be distinct and increasing")
        if any(origin < train - 1 or origin + horizon >= len(times) for origin in requested):
            raise ValueError("Explicit origin lacks full training history or forecast observations")
        return requested
    if maximum is None or maximum <= 0:
        raise ValueError("Maximum origin count must be positive")
    return list(range(train - 1, len(times) - horizon, stride))[:maximum]


def save_input(
    path: Path, times: FloatArray, observations: FloatArray, metadata: dict,
    truth: dict[str, FloatArray] | None = None,
) -> dict:
    if path.exists():
        raise FileExistsError(f"Preserving existing input archive: {path}")
    arrays = {"times": times, "observations": observations}
    if truth is not None:
        arrays.update({f"truth__{key}": values for key, values in truth.items()})
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("xb") as handle:
        np.savez_compressed(handle, **arrays,
                            schema=np.asarray("nonlinear-rhythm-input/1"),
                            metadata_json=np.asarray(canonical_json(metadata)))
    temporary.replace(path)
    return {"file": path.name, "sha256": file_hash(path),
            "arrays": {name: array_record(values) for name, values in arrays.items()},
            "inference_array_names": ["times", "observations"],
            "truth_prefix": "truth__", "truth_provided_to_replay": False}


def fit_diagnostics(result: dict) -> dict:
    """Count serialized fit records; do not reinterpret them as solver attempts."""
    families: dict[str, Counter] = {}
    maximum_frequency = 0.0
    for record in result["records"]:
        for fit in record["fits"].values():
            family = fit["family"]
            counts = families.setdefault(family, Counter())
            counts["stored_fit_records"] += 1
            counts["optimizer_nonsuccess_records"] += not fit["optimizer_success"]
            counts["seed_retained_records"] += bool(fit.get("seed_retained", False))
            counts["rank_deficient_records"] += fit["rank"] < fit["columns"]
            maximum_frequency = max(maximum_frequency, fit["maximum_modeled_frequency"])
    return {"counting_unit": "Unique fit_id within each origin, possibly shared by multiple complexity policies",
            "families": {name: dict(counts) for name, counts in families.items()},
            "maximum_modeled_frequency_hz": maximum_frequency}


def run_one(
    name: str, times: FloatArray, observations: FloatArray, metadata: dict,
    config: Config, hashes: dict[str, str], protocol_receipt: dict | None,
    input_receipt: dict, origins: list[int] | None, development_smoke: bool,
) -> dict:
    started = time.monotonic()
    output = {
        "schema": "nonlinear-rhythm-experiment/1", "name": name,
        "config": config_record(config),
        "config_sha256": hashlib.sha256(canonical_json(config_record(config)).encode()).hexdigest(),
        "source_sha256": hashes, "protocol": protocol_receipt,
        "times": array_record(times), "observations": array_record(observations),
        "array_hash_convention": "NumPy tobytes(order=C); dtype and shape recorded separately",
        "metadata": metadata, "input_archive": input_receipt,
        "run_kind": "development_smoke" if development_smoke else "complete_requested_scope",
        "requested_origins": origins,
        "truth_provided_to_replay": False, "nominal_rate_matching_performed": False,
    }
    try:
        # Only these two arrays and the frozen public configuration enter replay.
        result = replay(times, observations, config=config, origins=origins)
        output["replay"] = result
        output["summary"] = result["summary"]
        output["fit_diagnostics"] = fit_diagnostics(result)
        output["input_arrays_unchanged_after_replay"] = (
            array_record(times) == output["times"] and array_record(observations) == output["observations"])
        if not output["input_arrays_unchanged_after_replay"]:
            raise ValueError("Replay mutated archived input arrays")
        output["status"] = "completed"
    except KeyboardInterrupt:
        output["status"] = "interrupted"
        output["error"] = {"type": "KeyboardInterrupt", "message": "Research replay interrupted",
                           "traceback": traceback.format_exc()}
    except Exception as error:
        output["status"] = "failed"
        output["error"] = {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
    output["elapsed_seconds"] = time.monotonic() - started
    return output


def compact_entry(output: dict, path: Path) -> dict:
    fields = ("name", "seed", "status", "elapsed_seconds", "times", "observations", "metadata",
              "input_archive", "run_kind", "requested_origins", "summary", "fit_diagnostics", "error")
    entry = {key: output[key] for key in fields if key in output}
    entry["file"] = path.name
    entry["sha256"] = file_hash(path)
    return entry


def native_inputs(path: Path, full: bool) -> list[tuple[str, FloatArray, FloatArray, dict]]:
    with np.load(path, allow_pickle=False) as data:
        if str(data["schema"]) != "schism-native-band-evidence/1":
            raise ValueError("Unexpected native evidence schema")
        times = np.asarray(data["time_seconds"], dtype=np.float64)
        bands = np.asarray(data["band_envelopes"], dtype=np.float64)
        epochs = np.asarray(data["stream_epoch"])
        sample_indices = np.asarray(data["sample_index"])
        source = str(data["source_sha256"])
        wheel = str(data["wheel_sha256"])
    if bands.shape != (len(times), 6):
        raise ValueError("Expected all six raw native band-envelope channels")
    selections = [("native_full", np.ones(len(times), dtype=bool), None)] if full else [
        (f"native_{int(start)}_{int(end)}", (times >= start) & (times < end), [start, end])
        for start, end in NATIVE_CONTEXTS
    ]
    output = []
    for name, mask, context in selections:
        if not np.any(mask) or len(np.unique(epochs[mask])) != 1:
            raise ValueError("Native scope is empty or crosses an epoch change")
        row_indices = np.flatnonzero(mask)
        metadata = {
            "kind": "native_full_recording" if full else "native_recording_context",
            "context_seconds": context, "context_interval": "left-inclusive, right-exclusive" if context else None,
            "evidence_sha256": file_hash(path), "source_audio_sha256": source, "native_wheel_sha256": wheel,
            "input": "All six raw native band_envelopes; no preprocessing or supplied musical rates",
            "evidence_row_range_inclusive": [int(row_indices[0]), int(row_indices[-1])],
            "observation_time_range_seconds": [float(times[mask][0]), float(times[mask][-1])],
            "source_sample_index_range": [int(sample_indices[mask][0]), int(sample_indices[mask][-1])],
            "stream_epoch": int(epochs[mask][0]),
            "independence": "One known recording; overlapping contexts are not independent replicates",
            "native_scope_predeclared": True, "labels_used_for_fitting": False,
            "absolute_timestamps_retained": True,
        }
        output.append((name, times[mask].copy(), bands[mask].copy(), metadata))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--fixtures", nargs="+", choices=FIXTURE_NAMES)
    parser.add_argument("--seconds", type=float, default=48.0)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--snapshot-sources", action="store_true")
    parser.add_argument("--native-evidence", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full-native", action="store_true")
    mode.add_argument("--contexts-native", action="store_true")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--origins", type=int, nargs="+", help="Zero-based local input sample indices, development smoke only")
    subset.add_argument("--max-origins", type=int, help="Initial scheduled origins, development smoke only")
    parser.add_argument("--development-smoke", action="store_true")
    args = parser.parse_args()
    native = args.native_evidence is not None
    if native != bool(args.full_native or args.contexts_native):
        parser.error("Native mode requires --native-evidence and exactly one of --full-native/--contexts-native")
    if native and (args.seed or args.fixtures or args.development_smoke):
        parser.error("Native mode is separate from synthetic development or held-out jobs")
    if (args.origins is not None or args.max_origins is not None) and not args.development_smoke:
        parser.error("Origin subsets require --development-smoke")
    seeds = [] if native else list(dict.fromkeys(args.seed or [43]))
    names = [] if native else list(dict.fromkeys(args.fixtures or FIXTURE_NAMES))
    if args.development_smoke and seeds != [43]:
        parser.error("Development smoke runs use only seed43")
    if args.protocol is None and (native or any(seed != 43 for seed in seeds)):
        parser.error("Held-out and native runs require the frozen protocol")
    if not args.development_smoke and args.seconds != 48.0:
        parser.error("Different duration requires --development-smoke before protocol freeze")
    if args.output_directory.exists() and any(args.output_directory.iterdir()):
        parser.error("Use a new or empty output directory; existing artifacts are preserved")

    config = Config()
    hashes = source_hashes()
    protocol_receipt = None
    if args.protocol is not None:
        protocol = json.loads(args.protocol.read_text())
        try:
            validate_protocol(protocol, config, hashes, seeds, names, args.seconds,
                              file_hash(args.native_evidence) if native else None, args.development_smoke)
        except ValueError as error:
            parser.error(str(error))
        protocol_receipt = {"file": args.protocol.name, "sha256": file_hash(args.protocol), "validated": True}
    native_jobs = native_inputs(args.native_evidence, args.full_native) if native else []
    args.output_directory.mkdir(parents=True, exist_ok=True)
    snapshots = {}
    if args.snapshot_sources:
        snapshot_directory = args.output_directory / "source-snapshot"
        snapshot_directory.mkdir()
        for name, expected in hashes.items():
            data = Path(__file__).with_name(name).read_bytes()
            if hashlib.sha256(data).hexdigest() != expected:
                raise RuntimeError("Producer changed during source snapshot")
            (snapshot_directory / name).write_bytes(data)
            snapshots[name] = f"source-snapshot/{name}"
    index_path = args.output_directory / "index.json"
    index = {
        "schema": "nonlinear-rhythm-research-index/1", "started_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": hashes, "source_snapshots": snapshots, "protocol": protocol_receipt,
        "config": config_record(config),
        "config_sha256": hashlib.sha256(canonical_json(config_record(config)).encode()).hexdigest(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "thread_environment": {name: os.environ.get(name) for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
        "seeds": seeds, "fixtures": names, "seconds": None if native else args.seconds,
        "native_scope": "full_recording" if args.full_native else ("legacy_overlapping_contexts" if args.contexts_native else None),
        "native_evidence_sha256": file_hash(args.native_evidence) if native else None,
        "run_kind": "development_smoke" if args.development_smoke else ("frozen" if protocol_receipt else "unfrozen_development"),
        "requested_origin_subset": {"origins": args.origins, "max_origins": args.max_origins},
        "truth_provided_to_replay": False, "nominal_rate_matching_performed": False,
        "evaluation_scope": "Prequential predictive representations; paired controls and one recording are not independent replicates",
        "requested_jobs": len(native_jobs) if native else len(seeds) * len(names),
        "experiments": [], "status": "running",
    }
    write_json(index_path, index)
    jobs = [(None, name, times, bands, metadata) for name, times, bands, metadata in native_jobs] if native else [
        (seed, name, None, None, None) for seed in seeds for name in names
    ]
    interrupted = False
    for seed, name, times, observations, metadata in jobs:
        started = time.monotonic()
        filename_base = f"seed{seed}_{name}" if seed is not None else name
        if args.development_smoke:
            filename_base = "smoke_" + filename_base
        output_path = args.output_directory / f"{filename_base}.json"
        print(json.dumps({"event": "starting", "name": name, "seed": seed, "run_kind": index["run_kind"]}), flush=True)
        fixture: MixedFixture | None = None
        try:
            if seed is not None:
                fixture = make_fixture(name, seed=seed, seconds=args.seconds)
                times, observations, metadata = fixture.times, fixture.observations, fixture.metadata
            assert times is not None and observations is not None and metadata is not None
            origins = selected_origins(times, observations, config, args.origins, args.max_origins)
            input_receipt = save_input(args.output_directory / f"input_{filename_base}.npz", times, observations,
                                       metadata, fixture.truth if fixture is not None else None)
            output = run_one(name, times, observations, metadata, config, hashes, protocol_receipt,
                             input_receipt, origins, args.development_smoke)
        except KeyboardInterrupt:
            output = {"name": name, "status": "interrupted", "elapsed_seconds": time.monotonic() - started,
                      "error": {"type": "KeyboardInterrupt", "message": "Input preparation interrupted", "traceback": traceback.format_exc()}}
        except Exception as error:
            output = {"name": name, "status": "failed", "elapsed_seconds": time.monotonic() - started,
                      "error": {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}}
        if seed is not None:
            output["seed"] = seed
        write_json(output_path, output)
        index["experiments"].append(compact_entry(output, output_path))
        write_json(index_path, index, update=True)
        print(json.dumps({"event": "finished", "name": name, "seed": seed, "status": output["status"],
                          "elapsed_seconds": output["elapsed_seconds"], "file": output_path.name}), flush=True)
        if output["status"] == "interrupted":
            interrupted = True
            break
    ending_hashes = source_hashes()
    index["source_sha256_at_end"] = ending_hashes
    index["producer_sources_unchanged_during_run"] = hashes == ending_hashes
    index["finished_utc"] = datetime.now(timezone.utc).isoformat()
    failed = any(entry["status"] != "completed" for entry in index["experiments"])
    index["status"] = "interrupted" if interrupted else ("completed_with_failures" if failed else "completed")
    if ending_hashes != hashes:
        index["status"] = "producer_source_changed_during_run"
    write_json(index_path, index, update=True)
    print(json.dumps({"index": str(index_path.resolve()), "status": index["status"],
                      "experiments": len(index["experiments"])}), flush=True)
    if interrupted:
        sys.exit(130)
    if failed or ending_hashes != hashes:
        sys.exit(1)


if __name__ == "__main__":
    main()
