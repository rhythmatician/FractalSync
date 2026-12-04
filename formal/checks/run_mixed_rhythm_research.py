#!/usr/bin/env python3
"""Reproducible offline mixed-rhythm experiments and post-replay diagnostics.

Inference receives only time and observed channels. Synthetic truth comparisons
run after replay. Predictive preference is not a causal-origin classification.
Use a fresh output directory to retain prior successful and failed experiments.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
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
from numpy.typing import NDArray
import scipy

from mixed_rhythm_fixtures import FIXTURE_NAMES, MixedFixture, make_fixture
from mixed_rhythm_models import FAMILIES, ModelConfig, WaveSpec, bounds_for, hop_count, replay


FloatArray = NDArray[np.float64]
NATIVE_CONTEXTS = ((20.0, 44.0), (352.0, 376.0), (368.0, 392.0), (380.0, 404.0))
PRODUCERS = ("mixed_rhythm_fixtures.py", "mixed_rhythm_models.py", "run_mixed_rhythm_research.py")


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes() -> dict[str, str]:
    return {name: file_hash(Path(__file__).with_name(name)) for name in PRODUCERS}


def array_record(array: FloatArray) -> dict:
    return {"shape": list(array.shape), "dtype": str(array.dtype),
            "sha256": hashlib.sha256(array.tobytes(order="C")).hexdigest()}


def finite_summary(values: list[float]) -> dict:
    finite = np.asarray([x for x in values if math.isfinite(x)], dtype=np.float64)
    return {"count": len(values), "finite_count": len(finite),
            "minimum": float(np.min(finite)) if len(finite) else None,
            "median": float(np.median(finite)) if len(finite) else None,
            "mean": float(np.mean(finite)) if len(finite) else None,
            "maximum": float(np.max(finite)) if len(finite) else None}


def sanitized_json(value, path: str = "$") -> tuple[dict | list | str | int | float | bool | None, list[dict]]:
    """Retain locations/signs of nonfinite failures while writing strict JSON."""
    failures = []
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            converted, found = sanitized_json(item, f"{path}.{key}")
            result[str(key)] = converted
            failures.extend(found)
        return result, failures
    if isinstance(value, (list, tuple)):
        result = []
        for index, item in enumerate(value):
            converted, found = sanitized_json(item, f"{path}[{index}]")
            result.append(converted)
            failures.extend(found)
        return result, failures
    if isinstance(value, float) and not math.isfinite(value):
        return None, [{"path": path, "value": repr(value)}]
    return value, failures


def write_json(path: Path, value: dict) -> None:
    converted, failures = sanitized_json(value)
    if failures:
        assert isinstance(converted, dict)
        converted["nonfinite_fields_preserved_as_null"] = failures
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(converted, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def origin_rates(fit: dict, origin_time: float) -> list[float]:
    parameters = fit["parameters"]
    elapsed = origin_time - fit["center_seconds"]
    base = [parameters[i] * (1.0 + parameters[i + 1] * elapsed)
            for i in range(0, len(parameters), 2)]
    if fit["family"] == "shared_pair":
        return [float(base[0] * order) for order in fit["ratio"]]
    return [float(rate) for rate in base]


def permutation_rate_error(estimated: list[float], truth: list[float]) -> dict:
    """Match two rates by mean absolute log ratio; labels are not estimator input."""
    if len(estimated) != 2 or len(truth) != 2 or min(*estimated, *truth) <= 0:
        raise ValueError("Two positive estimated and true instantaneous rates required")
    permutations = ((0, 1), (1, 0))
    permutation = min(permutations, key=lambda p: sum(
        abs(math.log(estimated[p[i]] / truth[i])) for i in range(2)))
    matched = [estimated[permutation[i]] for i in range(2)]
    errors = [abs(matched[i] - truth[i]) / truth[i] for i in range(2)]
    return {"estimated_rates_hz": estimated, "truth_rates_hz": truth,
            "estimate_indices_in_truth_order": list(permutation),
            "absolute_relative_errors": errors, "maximum_relative_error": max(errors),
            "both_within_2pct": max(errors) <= .02, "both_within_5pct": max(errors) <= .05}


def posthoc_truth_scores(result: dict, fixture: MixedFixture) -> dict:
    """Called only once replay has returned; never changes a fitted prediction."""
    present = fixture.truth["source_present"]
    ambiguity = fixture.metadata["identifiability_cautions"]
    records = []
    if np.sum(present > 0) < 2:
        return {"scope": "post-replay nominal latent-rate diagnostics only",
                "status": "skipped_fewer_than_two_observed_sources",
                "causal_labels_scored": False, "identifiability_cautions": ambiguity,
                "source_present": present.tolist(), "records": [], "summary": {}}
    for record in result["records"]:
        index = record["origin"]
        truth = [float(x) for x in fixture.truth["source_rate_hz"][index]]
        row = {"origin": index, "time_seconds": record["time_seconds"], "families": {}}
        for family in ("shared_pair", "two_phase"):
            estimated = origin_rates(record["fits"][family], record["time_seconds"])
            row["families"][family] = permutation_rate_error(estimated, truth)
        records.append(row)
    summary = {}
    for family in ("shared_pair", "two_phase"):
        rows = [record["families"][family] for record in records]
        summary[family] = {
            "origins": len(rows),
            "maximum_relative_error": finite_summary([row["maximum_relative_error"] for row in rows]),
            "both_within_2pct_count": sum(row["both_within_2pct"] for row in rows),
            "both_within_5pct_count": sum(row["both_within_5pct"] for row in rows),
        }
    return {"scope": "Post-replay nominal latent-rate matching, not source identification or relationship accuracy",
            "status": "diagnostic_only", "causal_labels_scored": False,
            "matching_rule": "Permutation minimizes mean absolute log rate ratio at the forecast origin",
            "identifiability_cautions": ambiguity,
            "alias_warning": "A valid doubled/halved representation can fail this nominal-rate comparison",
            "records": records, "summary": summary}


def matched_forecast_summary(result: dict, config: ModelConfig) -> dict:
    records = result["records"]
    matured = []
    baseline_choices = []
    for index, record in enumerate(records):
        history = records[max(0, index - config.history_blocks):index]
        if len(history) < config.minimum_history_blocks:
            continue
        # This additional selector reconstructs a baseline choice using only
        # losses that were already available at the current origin. Current
        # future losses are accessed only after choosing the baseline.
        chosen = min(("mean", "ar"), key=lambda name: np.mean([r["losses"][name] for r in history]))
        baseline_choices.append({"origin": record["origin"], "selected": chosen,
                                 "loss": record["losses"][chosen]})
        matured.append(record)
    names = ("mean", "ar", *FAMILIES)
    mature_losses = {name: float(np.mean([r["losses"][name] for r in matured])) if matured else None
                     for name in names}
    selected = float(np.mean([r["selected_loss"] for r in matured])) if matured else None
    baseline = float(np.mean([r["loss"] for r in baseline_choices])) if baseline_choices else None
    return {
        "normalization": "Per-channel training-window SD; mean squared standardized error, then equal forecast-block average",
        "all_origins": len(records),
        "all_origin_model_nmse": {name: float(np.mean([r["losses"][name] for r in records])) for name in names},
        "all_origin_selected_nmse": float(np.mean([r["selected_loss"] for r in records])),
        "mature_origins": len(matured),
        "mature_origin_indices": [r["origin"] for r in matured],
        "mature_origin_model_nmse": mature_losses,
        "mature_selected_nmse": selected,
        "mature_baseline_only_selector_nmse": baseline,
        "mature_selected_relative_gain_vs_baseline_selector": (
            (baseline - selected) / baseline if baseline is not None and baseline > 0 and selected is not None else None),
        "mature_selections": dict(Counter(r["selected"] for r in matured)),
        "mature_baseline_only_selections": dict(Counter(r["selected"] for r in baseline_choices)),
        "baseline_only_selector_rule": "Choose mean or AR by the same past matured loss history; no current/future loss in choice",
        "baseline_only_selector_records": baseline_choices,
    }


def fit_diagnostics(result: dict, times: FloatArray, config: ModelConfig) -> dict:
    dt = float((times[16] - times[0]) / 16)
    train = hop_count(config.train_seconds, dt)
    diagnostics = {}
    for family in FAMILIES:
        rows = []
        spec_counts = Counter()
        candidate_counts = Counter()
        optimizer_failures = 0
        candidate_optimizer_failures = 0
        candidate_total = 0
        bounds_hits = 0
        rank_deficient = 0
        deficient_conditional = 0
        conditions = []
        recovered_rates = []
        for record in result["records"]:
            fit = record["fits"][family]
            ratio = tuple(fit["ratio"]) if fit["ratio"] is not None else None
            orders = tuple(tuple(int(h) for h in group) for group in fit["orders"])
            key = json.dumps({"ratio": ratio, "harmonic_counts": [len(group) for group in orders],
                              "orders": orders}, separators=(",", ":"))
            spec_counts[key] += 1
            parameters = fit["parameters"]
            extent = max(abs(times[record["origin"] - train + 1] - fit["center_seconds"]),
                         record["forecast_end_seconds"] - fit["center_seconds"])
            bounds = bounds_for(WaveSpec(family, orders, ratio), extent, config)
            parameter_hits = [i for i, (value, (low, high)) in enumerate(zip(parameters, bounds, strict=True))
                              if min(value - low, high - value) <= 1e-6 * max(1.0, high - low)]
            bounds_hits += bool(parameter_hits)
            optimizer_failures += not fit["optimizer_success"]
            rank_deficient += fit["rank"] < fit["columns"]
            conditional = fit.get("conditional_rank_per_family", [])
            deficient_conditional += bool(conditional) and min(conditional) == 0
            conditions.append(fit["condition_number"])
            rates = origin_rates(fit, record["time_seconds"])
            recovered_rates.extend(rates)
            for alias in fit["competing_validation_aliases"]:
                candidate_total += 1
                candidate_optimizer_failures += not alias["optimizer_success"]
                candidate_key = json.dumps({"ratio": alias["ratio"],
                                            "harmonic_counts": [len(group) for group in alias["orders"]]},
                                           separators=(",", ":"))
                candidate_counts[candidate_key] += 1
            rows.append({"origin": record["origin"], "time_seconds": record["time_seconds"],
                         "instantaneous_component_rates_hz": rates,
                         "global_bound_parameter_indices": parameter_hits,
                         "columns": fit["columns"], "rank": fit["rank"],
                         "optimizer_success": fit["optimizer_success"]})
        diagnostics[family] = {
            "fits": len(rows), "final_optimizer_failure_count": optimizer_failures,
            "inner_candidate_count": candidate_total,
            "inner_candidate_optimizer_failure_count": candidate_optimizer_failures,
            "global_bound_hit_fit_count": bounds_hits,
            "bound_definition": "Full-training global bounds; local seed-neighborhood boundary is not serialized by model",
            "rank_deficient_fit_count": rank_deficient,
            "zero_conditional_family_rank_fit_count": deficient_conditional,
            "condition_number": finite_summary(conditions),
            "instantaneous_component_rate_hz": finite_summary(recovered_rates),
            "selected_spec_frequencies": dict(spec_counts),
            "inner_candidate_spec_frequencies": dict(candidate_counts),
            "records": rows,
        }
    states = Counter()
    for record in result["records"]:
        if "predictive_evidence" in record:
            states[str(record["predictive_evidence"]["outcome"])] += 1
            continue
        for key in ("predictive_evidence_state", "evidence_state"):
            if key in record:
                state = record[key]
                states[json.dumps(state, sort_keys=True) if isinstance(state, dict) else str(state)] += 1
                break
    return {"families": diagnostics, "predictive_evidence_state_counts": dict(states)}


def compact_entry(output: dict, filename: str) -> dict:
    if output["status"] != "completed":
        return {"name": output["name"], "status": output["status"], "file": filename,
                "error": output.get("error"), "elapsed_seconds": output["elapsed_seconds"]}
    diagnostics = output["fit_diagnostics"]
    families = {family: {key: value for key, value in rows.items() if key != "records"}
                for family, rows in diagnostics["families"].items()}
    matched = {key: value for key, value in output["matched_forecasts"].items()
               if key != "baseline_only_selector_records"}
    entry = {
        "name": output["name"], "status": "completed", "file": filename,
        "elapsed_seconds": output["elapsed_seconds"], "observations": output["observations"],
        "times": output["times"], "metadata": output["metadata"],
        "matched_forecasts": matched, "fit_diagnostics": families,
        "predictive_evidence_state_counts": diagnostics["predictive_evidence_state_counts"],
    }
    if "truth_scores" in output:
        scores = output["truth_scores"]
        entry["truth_scores"] = {key: value for key, value in scores.items() if key != "records"}
    return entry


def run_one(
    name: str, times: FloatArray, observations: FloatArray, metadata: dict,
    config: ModelConfig, hashes: dict[str, str], fixture: MixedFixture | None = None,
) -> dict:
    start = time.monotonic()
    output = {"schema": "mixed-rhythm-experiment/1", "name": name,
              "config": asdict(config), "source_sha256": hashes,
              "times": array_record(times), "observations": array_record(observations),
              "array_hash_convention": "NumPy tobytes(order=C); dtype and shape are recorded separately",
              "metadata": metadata}
    try:
        result = replay(times, observations, config)
        output["replay"] = result
        # No truth has been read by the inference call above.
        output["matched_forecasts"] = matched_forecast_summary(result, config)
        output["fit_diagnostics"] = fit_diagnostics(result, times, config)
        if fixture is not None:
            output["truth_scores"] = posthoc_truth_scores(result, fixture)
        output["status"] = "completed"
    except KeyboardInterrupt:
        output["status"] = "interrupted"
        output["error"] = {"type": "KeyboardInterrupt", "message": "Research replay interrupted",
                           "traceback": traceback.format_exc()}
    except Exception as error:
        output["status"] = "failed"
        output["error"] = {"type": type(error).__name__, "message": str(error),
                           "traceback": traceback.format_exc()}
    output["elapsed_seconds"] = time.monotonic() - start
    return output


def native_inputs(path: Path) -> list[tuple[str, FloatArray, FloatArray, dict]]:
    """Prepare declared overlapping contexts from raw native bands, without labels."""
    with np.load(path, allow_pickle=False) as data:
        schema = str(data["schema"])
        if schema != "schism-native-band-evidence/1":
            raise ValueError(f"Unexpected native evidence schema: {schema}")
        times = np.asarray(data["time_seconds"], dtype=np.float64)
        bands = np.asarray(data["band_envelopes"], dtype=np.float64)
        epochs = np.asarray(data["stream_epoch"])
        source = str(data["source_sha256"])
        wheel = str(data["wheel_sha256"])
    if bands.shape != (len(times), 6):
        raise ValueError("Expected all six raw native band-envelope channels")
    output = []
    digest = file_hash(path)
    for start, end in NATIVE_CONTEXTS:
        mask = (times >= start) & (times < end)
        if not np.any(mask) or len(np.unique(epochs[mask])) != 1:
            raise ValueError("Native context is empty or spans an epoch change")
        metadata = {
            "kind": "native_recording_probe", "context_seconds": [start, end],
            "context_interval": "left-inclusive, right-exclusive",
            "evidence_sha256": digest, "source_audio_sha256": source, "native_wheel_sha256": wheel,
            "input": "All six raw native band_envelopes; no external preprocessing or supplied musical rates",
            "independence": "Overlapping contexts from one recording; not independent replicates",
            "labels_used_for_fitting": False, "absolute_timestamps_retained": True,
        }
        output.append((f"native_{int(start)}_{int(end)}", times[mask].copy(), bands[mask].copy(), metadata))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--fixture", choices=FIXTURE_NAMES, action="append")
    parser.add_argument("--seconds", type=float, default=48.0)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--native-evidence", type=Path)
    parser.add_argument("--native-only", action="store_true")
    args = parser.parse_args()
    if args.native_only and args.native_evidence is None:
        parser.error("--native-only requires --native-evidence")
    seeds = list(dict.fromkeys(args.seed or [43]))
    names = list(dict.fromkeys(args.fixture or FIXTURE_NAMES))
    args.output_directory.mkdir(parents=True, exist_ok=True)
    index_path = args.output_directory / "index.json"
    if index_path.exists():
        parser.error("Use a fresh output directory so earlier experiments remain available")
    config = ModelConfig()
    hashes = source_hashes()
    snapshots = args.output_directory / "source-snapshot"
    snapshots.mkdir()
    for name, expected in hashes.items():
        data = Path(__file__).with_name(name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise RuntimeError("Producer changed during source snapshot; stop before inference")
        (snapshots / name).write_bytes(data)
    index = {
        "schema": "mixed-rhythm-research-index/1",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": hashes, "config": asdict(config),
        "source_snapshots": {name: f"source-snapshot/{name}" for name in PRODUCERS},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "thread_environment": {name: os.environ.get(name) for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
        "seeds": [] if args.native_only else seeds, "fixtures": [] if args.native_only else names,
        "seconds": args.seconds, "native_contexts_seconds": list(NATIVE_CONTEXTS) if args.native_evidence else [],
        "evaluation_scope": "Prequential predictive representations; no semantic causal labels are scored",
        "experiments": [], "status": "running",
    }
    write_json(index_path, index)
    jobs = []
    interrupted = False
    if not args.native_only:
        jobs.extend((seed, name) for seed in seeds for name in names)
    for seed, name in jobs:
        print(json.dumps({"event": "starting", "name": name, "seed": seed}), flush=True)
        fixture = make_fixture(name, seed=seed, seconds=args.seconds)
        output = run_one(name, fixture.times, fixture.observations, fixture.metadata, config, hashes, fixture)
        output["seed"] = seed
        filename = f"seed{seed}_{name}.json"
        write_json(args.output_directory / filename, output)
        entry = compact_entry(output, filename)
        entry["seed"] = seed
        index["experiments"].append(entry)
        write_json(index_path, index)
        progress = {"event": "completed", "name": name, "seed": seed,
                    "status": output["status"], "elapsed_seconds": output["elapsed_seconds"]}
        if output["status"] == "completed":
            progress["mature_nmse"] = output["matched_forecasts"]["mature_origin_model_nmse"]
            progress["mature_selected_nmse"] = output["matched_forecasts"]["mature_selected_nmse"]
            progress["mature_baseline_selector_nmse"] = output["matched_forecasts"]["mature_baseline_only_selector_nmse"]
        else:
            progress["error"] = output["error"]["message"]
        print(json.dumps(progress), flush=True)
        if output["status"] == "interrupted":
            interrupted = True
            break
    if args.native_evidence is not None and not interrupted:
        native_config = replace(config, train_seconds=12.0, validation_seconds=3.0,
                                horizon_seconds=1.0, stride_seconds=2.0)
        for name, times, bands, metadata in native_inputs(args.native_evidence):
            print(json.dumps({"event": "starting", "name": name}), flush=True)
            output = run_one(name, times, bands, metadata, native_config, hashes)
            filename = f"{name}.json"
            write_json(args.output_directory / filename, output)
            index["experiments"].append(compact_entry(output, filename))
            write_json(index_path, index)
            print(json.dumps({"event": "completed", "name": name, "status": output["status"],
                              "elapsed_seconds": output["elapsed_seconds"]}), flush=True)
            if output["status"] == "interrupted":
                interrupted = True
                break
    end_hashes = source_hashes()
    index["source_sha256_at_end"] = end_hashes
    index["producer_sources_unchanged_during_run"] = hashes == end_hashes
    index["finished_utc"] = datetime.now(timezone.utc).isoformat()
    failed = any(item["status"] != "completed" for item in index["experiments"])
    index["status"] = "interrupted" if interrupted else ("completed_with_failures" if failed else "completed")
    if hashes != end_hashes:
        index["status"] = "producer_source_changed_during_run"
    write_json(index_path, index)
    print(json.dumps({"index": str(index_path.resolve()), "status": index["status"],
                      "experiments": len(index["experiments"])}), flush=True)
    if interrupted:
        sys.exit(130)
    if failed or hashes != end_hashes:
        sys.exit(1)


if __name__ == "__main__":
    main()
