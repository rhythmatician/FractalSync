#!/usr/bin/env python3
"""Reconstruct native experiment forecasts without importing inference modules.

Accept one or more native experiment JSON files, or a result directory with an
index. The supplied frozen protocol and canonical NPZ determine the provenance
and sampled training/forecast support. Verify bundled source snapshots, or pass
--source-directory to verify the exact producer files in a pinned repository.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


EXPECTED_PROTOCOL_SHA256 = "88aa942dac243280d5ebd86bf49191ab40eee3f0f25e83a67c5a2cf5db892ff2"
FAMILIES = ("pulse", "periodic", "shared_pair", "two_phase")
ALL_NAMES = ("mean", "ar", *FAMILIES)
PRODUCERS = {"mixed_rhythm_fixtures.py", "mixed_rhythm_models.py", "run_mixed_rhythm_research.py"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def close(actual, expected, label: str, rtol: float = 2e-12, atol: float = 2e-12) -> float:
    actual, expected = np.asarray(actual), np.asarray(expected)
    require(np.isfinite(actual).all() and np.isfinite(expected).all(), f"Nonfinite {label}")
    require(np.allclose(actual, expected, rtol=rtol, atol=atol), f"Mismatch: {label}")
    return float(np.max(np.abs(actual - expected)))


def audit(protocol_path: Path, evidence_path: Path, experiment_paths: list[Path],
          source_directory: Path | None = None) -> dict:
    require(sha256(protocol_path) == EXPECTED_PROTOCOL_SHA256, "Unexpected frozen protocol")
    protocol = json.loads(protocol_path.read_text())
    expected_sources = protocol["source_sha256"]
    require(sha256(evidence_path) == protocol["native_evidence_sha256"], "Native evidence hash mismatch")
    with np.load(evidence_path, allow_pickle=False) as source:
        times = source["time_seconds"].copy()
        bands = source["band_envelopes"].copy()
        audio_hash = str(source["source_sha256"])
        wheel_hash = str(source["wheel_sha256"])
    result_source_hashes = {}
    for directory in dict.fromkeys(path.parent for path in experiment_paths):
        source_root = source_directory if source_directory is not None else directory / "source-snapshot"
        experiment_index = json.loads((directory / "index.json").read_text())
        require(set(experiment_index["source_sha256"]) == PRODUCERS, "Incomplete producer provenance")
        for name, digest in experiment_index["source_sha256"].items():
            require(digest == expected_sources[name], f"Index source hash mismatch: {name}")
            require((source_root / name).is_file(),
                    f"Missing source file {name}; supply --source-directory for a pinned repository")
            require(sha256(source_root / name) == digest, f"Producer source hash mismatch: {name}")
            result_source_hashes[name] = digest
        if "driver_sha256" in experiment_index:
            require(sha256(source_root / "audit_mixed_rhythm_recording.py") ==
                    experiment_index["driver_sha256"], "Exploratory driver source hash mismatch")
    quantization = protocol["duration_quantization"]
    training_hops = quantization["training_hops"]
    horizon_hops = quantization["forecast_hops"]
    stride_hops = quantization["stride_hops"]
    summaries = []
    for path in experiment_paths:
        result = json.loads(path.read_text())
        require(result["status"] == "completed", f"Unsuccessful result: {path.name}")
        require(result["config"] == protocol["config"], f"Changed configuration: {path.name}")
        require(set(result["source_sha256"]) == PRODUCERS, "Incomplete result producer provenance")
        for name, digest in result["source_sha256"].items():
            require(digest == expected_sources[name], f"Result source hash mismatch: {name}")
        metadata = result["metadata"]
        start, end = metadata["context_seconds"]
        require(np.isfinite([start, end]).all() and start < end, "Invalid context interval")
        require(metadata["context_interval"] == "left-inclusive, right-exclusive", "Unknown context convention")
        require(metadata["source_audio_sha256"] == audio_hash, "Audio source hash mismatch")
        require(metadata["native_wheel_sha256"] == wheel_hash, "Native wheel hash mismatch")
        require(metadata["evidence_sha256"] == protocol["native_evidence_sha256"],
                "Result evidence hash mismatch")
        require(metadata["labels_used_for_fitting"] is False, "Unexpected fitted labels")
        mask = (times >= start) & (times < end)
        local_times, local_bands = times[mask], bands[mask]
        for name, array in (("times", local_times), ("observations", local_bands)):
            require(result[name]["sha256"] == hashlib.sha256(array.tobytes(order="C")).hexdigest(),
                    f"Input array hash mismatch: {path.name}, {name}")
            require(result[name]["shape"] == list(array.shape), f"Input shape mismatch: {name}")
            require(result[name]["dtype"] == str(array.dtype), f"Input dtype mismatch: {name}")
        records = result["replay"]["records"]
        expected_origins = list(range(training_hops - 1, len(local_times) - horizon_hops, stride_hops))
        require([r["origin"] for r in records] == expected_origins, "Unexpected forecast origins")
        maximum_loss_error = 0.
        maximum_prediction_error = 0.
        maximum_scale_relative_error = 0.
        maximum_frequency = 0.
        losses_by_name = {name: [] for name in ALL_NAMES}
        audit_records = []
        for record in records:
            origin = record["origin"]
            train_t = local_times[origin - training_hops + 1:origin + 1]
            train_y = local_bands[origin - training_hops + 1:origin + 1]
            future_t = local_times[origin + 1:origin + horizon_hops + 1]
            future_y = local_bands[origin + 1:origin + horizon_hops + 1]
            independent_mean = np.mean(train_y, axis=0)
            independent_scale = np.std(train_y, axis=0)
            require(np.all(independent_scale > 0), "This native audit expects varying observed bands")
            close(record["time_seconds"], train_t[-1], "Forecast origin time", atol=0., rtol=0.)
            close(record["forecast_end_seconds"], future_t[-1], "Forecast endpoint", atol=0., rtol=0.)
            predictions = {
                "mean": np.broadcast_to(record["baseline_forecasts"]["mean"], future_y.shape),
                "ar": np.asarray(record["baseline_forecasts"]["ar"]),
            }
            close(predictions["mean"][0], independent_mean, "Mean baseline", atol=1e-18)
            require(predictions["ar"].shape == future_y.shape, "AR forecast shape mismatch")
            for name in FAMILIES:
                fit = record["fits"][name]
                center = float(fit["center_seconds"])
                close(center, .5 * (train_t[0] + train_t[-1]), "Phase center")
                parameters = np.asarray(fit["parameters"])
                coefficients = np.asarray(fit["coefficients"])
                mean = np.asarray(fit["training_mean"])
                scale = np.asarray(fit["training_scale"])
                close(mean, independent_mean, "Training mean", atol=1e-18)
                maximum_scale_relative_error = max(maximum_scale_relative_error,
                    close(scale / independent_scale, np.ones(6), "Training scale"))
                elapsed = future_t - center
                reconstructed = np.broadcast_to(coefficients[0], future_y.shape).copy()
                offset = 1
                local_maximum = 0.
                full_extent = np.concatenate((train_t, future_t)) - center
                for group, orders in enumerate(fit["orders"]):
                    frequency, chirp = parameters[2 * group:2 * group + 2]
                    phase = frequency * (elapsed + .5 * chirp * elapsed ** 2)
                    rates = frequency * (1. + chirp * full_extent)
                    require(float(rates.min()) > 0, "Nonpositive modeled phase rate")
                    local_maximum = max(local_maximum, float(rates.max()) * max(orders))
                    for harmonic in orders:
                        angle = 2. * np.pi * harmonic * phase
                        reconstructed += np.cos(angle)[:, None] * coefficients[offset]
                        reconstructed += np.sin(angle)[:, None] * coefficients[offset + 1]
                        offset += 2
                require(offset == len(coefficients), "Coefficient/basis shape mismatch")
                require(local_maximum <= protocol["config"]["maximum_frequency"] + 1e-10,
                        "Modeled temporal frequency exceeds frozen ceiling")
                close(local_maximum, fit["maximum_modeled_frequency"], "Recorded frequency ceiling")
                maximum_frequency = max(maximum_frequency, local_maximum)
                predictions[name] = mean + reconstructed * scale
            per_channel = {}
            for name, prediction in predictions.items():
                maximum_prediction_error = max(maximum_prediction_error,
                    close(prediction[0], record["forecast_first"][name], "First forecast sample", atol=1e-15),
                    close(prediction[-1], record["forecast_last"][name], "Last forecast sample", atol=1e-15))
                errors = np.mean(((future_y - prediction) / independent_scale) ** 2, axis=0)
                loss = float(np.mean(errors))
                maximum_loss_error = max(maximum_loss_error,
                    close(loss, record["losses"][name], "Reported forecast loss"))
                losses_by_name[name].append(loss)
                per_channel[name] = errors.tolist()
            close(record["selected_loss"], record["losses"][record["selected"]], "Selected loss")
            past = records[max(0, len(audit_records) - protocol["config"]["history_blocks"]):len(audit_records)]
            selected = (min(ALL_NAMES, key=lambda name: np.mean([r["losses"][name] for r in past]))
                        if len(past) >= protocol["config"]["minimum_history_blocks"] else "mean")
            require(selected == record["selected"], "Selection disagrees with matured history")
            audit_records.append({"time_seconds": record["time_seconds"],
                                  "forecast_end_seconds": record["forecast_end_seconds"],
                                  "selected": selected,
                                  "predictive_outcome": record["predictive_evidence"]["outcome"],
                                  "per_channel_nmse": per_channel})
        reported = result["matched_forecasts"]
        for name in ALL_NAMES:
            close(np.mean(losses_by_name[name]), reported["all_origin_model_nmse"][name],
                  "Aggregate forecast loss")
        first_mature = protocol["config"]["minimum_history_blocks"]
        mature = records[first_mature:]
        require(reported["mature_origin_indices"] == [r["origin"] for r in mature],
                "Mature-origin summary mismatch")
        selected_losses, baseline_losses = [], []
        for record_index, record in enumerate(records[first_mature:], start=first_mature):
            history = records[max(0, record_index - protocol["config"]["history_blocks"]):record_index]
            chosen = min(("mean", "ar"), key=lambda name: np.mean([r["losses"][name] for r in history]))
            baseline_losses.append(losses_by_name[chosen][record_index])
            selected_losses.append(losses_by_name[record["selected"]][record_index])
        if mature:
            for name in ALL_NAMES:
                close(np.mean(losses_by_name[name][first_mature:]),
                      reported["mature_origin_model_nmse"][name], "Mature aggregate forecast loss")
            baseline_loss, selected_loss = np.mean(baseline_losses), np.mean(selected_losses)
            close(baseline_loss, reported["mature_baseline_only_selector_nmse"], "Mature baseline selector loss")
            close(selected_loss, reported["mature_selected_nmse"], "Mature selected loss")
            if baseline_loss > 0:
                close((baseline_loss - selected_loss) / baseline_loss,
                      reported["mature_selected_relative_gain_vs_baseline_selector"], "Mature selector gain")
            else:
                require(reported["mature_selected_relative_gain_vs_baseline_selector"] is None,
                        "Undefined relative gain against a perfect baseline")
        else:
            require(all(value is None for value in reported["mature_origin_model_nmse"].values()),
                    "Unexpected mature model summary without mature origins")
            for key in ("mature_baseline_only_selector_nmse", "mature_selected_nmse",
                        "mature_selected_relative_gain_vs_baseline_selector"):
                require(reported[key] is None, f"Unexpected mature summary: {key}")
        summaries.append({
            "name": result["name"], "artifact_sha256": sha256(path),
            "evaluation_scope": metadata.get("evaluation_scope", "Predeclared native context"),
            "context_seconds": [start, end], "origins": len(records),
            "mature_origins": len(mature),
            "forecast_blocks_reconstructed": {name: len(records) for name in ALL_NAMES},
            "maximum_prediction_absolute_error": maximum_prediction_error,
            "maximum_loss_absolute_error": maximum_loss_error,
            "maximum_training_scale_relative_error": maximum_scale_relative_error,
            "maximum_modeled_frequency_hz": maximum_frequency,
            "all_origin_model_nmse": reported["all_origin_model_nmse"],
            "mature_origin_model_nmse": reported["mature_origin_model_nmse"],
            "mature_selected_nmse": reported["mature_selected_nmse"],
            "mature_baseline_only_selector_nmse": reported["mature_baseline_only_selector_nmse"],
            "mature_selected_relative_gain_vs_baseline_selector": reported["mature_selected_relative_gain_vs_baseline_selector"],
            "mature_selections": reported["mature_selections"],
            "predictive_outcome_counts": dict(Counter(r["predictive_outcome"] for r in audit_records)),
            "final_optimizer_failure_counts": {name: result["fit_diagnostics"]["families"][name]["final_optimizer_failure_count"]
                                                for name in FAMILIES},
            "global_bound_hit_counts": {name: result["fit_diagnostics"]["families"][name]["global_bound_hit_fit_count"]
                                         for name in FAMILIES},
            "rank_deficient_fit_counts": {name: result["fit_diagnostics"]["families"][name]["rank_deficient_fit_count"]
                                           for name in FAMILIES},
            "records": audit_records,
        })
    return {
        "schema": "mixed-native-independent-audit/1", "status": "passed",
        "method": "No inference-module imports; sum saved sine/cosine coefficients directly at every forecast timestamp, undo recorded normalization, compare NMSE using native training SD. Baselines use saved complete forecasts.",
        "protocol_sha256": sha256(protocol_path), "evidence_sha256": sha256(evidence_path),
        "source_audio_sha256": audio_hash, "native_wheel_sha256": wheel_hash,
        "source_hashes_match_protocol": True, "source_sha256": result_source_hashes,
        "source_verification_mode": ("explicit_source_directory" if source_directory is not None
                                     else "bundled_snapshots"),
        "audit_source_sha256": sha256(Path(__file__)),
        "total_origins": sum(row["origins"] for row in summaries),
        "total_full_waveform_blocks_reconstructed": 4 * sum(row["origins"] for row in summaries),
        "total_baseline_blocks_verified": 2 * sum(row["origins"] for row in summaries),
        "context_summaries": summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--results", type=Path, help="Native result directory containing index.json")
    source.add_argument("--experiment", action="append", type=Path,
                        help="Native experiment JSON; repeat for several files")
    parser.add_argument("--source-directory", type=Path,
                        help="Verify exact producer files here instead of bundled source snapshots")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.results is not None:
        result_index = json.loads((args.results / "index.json").read_text())
        experiments = [args.results / row["file"] for row in result_index["experiments"]]
    else:
        experiments = args.experiment
    if not experiments:
        raise ValueError("At least one native experiment is required")
    result = audit(args.protocol, args.evidence, experiments, args.source_directory)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "status": result["status"],
                      "total_origins": result["total_origins"],
                      "waveform_blocks": result["total_full_waveform_blocks_reconstructed"],
                      "baseline_blocks": result["total_baseline_blocks_verified"]}))


if __name__ == "__main__":
    main()
