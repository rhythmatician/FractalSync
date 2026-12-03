#!/usr/bin/env python3
"""Summarize a frozen nonlinear-rhythm experiment without selecting a policy.

Final mode requires the complete development run, all three declared held-out
seeds, the full native recording, and matching frozen sources and receipts.
--allow-incomplete creates a visibly labeled preview. No inference modules are
imported, no nominal-rate matching is performed, and no lambda is chosen here.
Listed source snapshots are verified when present. An absent snapshot may be
replaced only by the same hash-verified file in --source-directory.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np


BASELINES = ("mean", "ar", "trend")
FAMILIES = tuple(f"{kind}_{degree}_{wave}" for kind in ("shared", "separate")
                 for degree in (2, 3) for wave in (0, 1)) + ("periodic_3_0",)
HELD_OUT_SEEDS = (401, 503, 607)
EQUIVALENT_NAMES = ("common_cubic_phase", "commensurate_cubic_phase")
LABELS = {
    "common_quadratic_phase": "Common quadratic / phase kernel",
    "common_quadratic_physical": "Common quadratic / time kernel",
    "common_cubic_phase": "Common cubic / phase kernel",
    "common_cubic_physical": "Common cubic / time kernel",
    "common_cubic_phase_shape_change": "Cubic / phase kernel / shape change",
    "common_cubic_physical_shape_change": "Cubic / time kernel / shape change",
    "common_cubic_phase_mixing_change": "Cubic / phase kernel / mixing change",
    "common_cubic_physical_mixing_change": "Cubic / time kernel / mixing change",
    "separate_cubic_phase": "Separate cubic / phase kernel",
    "separate_cubic_physical": "Separate cubic / time kernel",
    "detuned_1pct_phase": "1% detuning from 3:4",
    "detuned_8pct_phase": "8% detuning from 3:4",
    "colored_noise": "Colored noise only",
    "commensurate_cubic_phase": "Equivalent cubic narrative",
    "common_quadratic_fourier": "Common quadratic / exact H4 control",
    "common_cubic_fourier": "Common cubic / exact H4 control",
}
FAMILY_LABELS = {
    "shared_2_0": "Shared\nQ / static", "shared_2_1": "Shared\nQ / affine",
    "shared_3_0": "Shared\nC / static", "shared_3_1": "Shared\nC / affine",
    "separate_2_0": "Separate\nQ / static", "separate_2_1": "Separate\nQ / affine",
    "separate_3_0": "Separate\nC / static", "separate_3_1": "Separate\nC / affine",
    "periodic_3_0": "Dense periodic",
}


def canonical(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""):
            result.update(block)
    return result.hexdigest()


def read_json(path: Path) -> tuple[dict, str]:
    data = path.read_bytes()
    value = json.loads(data)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value, hashlib.sha256(data).hexdigest()


def contained_path(directory: Path, relative: str) -> Path:
    path = (directory/relative).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise ValueError("Artifact receipt escapes its run directory")
    return path


def portable_path(path: str, root: Path) -> str:
    resolved = Path(path).resolve()
    return str(resolved.relative_to(root.resolve())) if resolved.is_relative_to(root.resolve()) else str(resolved)


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    if not all(math.isfinite(float(x)) for x in values):
        raise ValueError("A scored loss is nonfinite; it must not be silently dropped")
    return math.fsum(values)/len(values)


def gain(selected: float | None, baseline: float | None) -> float | None:
    return (baseline-selected)/baseline if selected is not None and baseline is not None and baseline > 1e-12 else None


def equal_number(actual: float | None, saved: float | None, label: str) -> None:
    if actual is None or saved is None:
        if actual != saved:
            raise ValueError(f"Missing-value mismatch: {label}")
    elif not math.isclose(actual, saved, rel_tol=2e-12, abs_tol=2e-12):
        raise ValueError(f"Saved aggregate differs from records: {label}: {actual} != {saved}")


def array_receipt(array: np.ndarray) -> dict:
    return {"shape": list(array.shape), "dtype": str(array.dtype),
            "sha256": hashlib.sha256(array.tobytes(order="C")).hexdigest()}


def verify_input(directory: Path, experiment: dict) -> np.ndarray:
    receipt = experiment["input_archive"]
    path = contained_path(directory, receipt["file"])
    if digest(path) != receipt["sha256"]:
        raise ValueError(f"Input archive hash mismatch: {path}")
    if receipt["inference_array_names"] != ["times", "observations"] or receipt["truth_provided_to_replay"]:
        raise ValueError("Unexpected inference-input contract")
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["schema"]) != "nonlinear-rhythm-input/1":
            raise ValueError("Unexpected input archive schema")
        if json.loads(str(archive["metadata_json"])) != experiment["metadata"]:
            raise ValueError("Archived input metadata differs from its result")
        times = np.asarray(archive["times"])
        observations = np.asarray(archive["observations"])
        for name, values in (("times", times), ("observations", observations)):
            actual = array_receipt(values)
            if actual != receipt["arrays"][name] or actual != experiment[name]:
                raise ValueError(f"Input array receipt mismatch: {path}: {name}")
    return times


def check_schedule(experiment: dict, times: np.ndarray, config: dict, incomplete: bool) -> None:
    records = experiment["replay"]["records"]
    dt = float(np.median(np.diff(times[:17])))
    def hops(seconds: float) -> int:
        return int(math.floor(seconds/dt+0.5+1e-8))
    train, horizon, stride = (hops(config[key]) for key in
                              ("train_seconds", "horizon_seconds", "stride_seconds"))
    expected = list(range(train-1, len(times)-horizon, stride))
    actual = [record["origin"] for record in records]
    requested = experiment["requested_origins"]
    if requested is not None:
        if not incomplete or experiment["run_kind"] != "development_smoke" or actual != requested:
            raise ValueError("An origin subset cannot enter the final complete matrix")
    elif actual != expected:
        raise ValueError("Saved replay does not cover the complete scheduled input")
    for index, record in enumerate(records):
        origin = record["origin"]
        equal_number(record["time_seconds"], float(times[origin]), "origin timestamp")
        equal_number(record["forecast_end_seconds"], float(times[origin+horizon]), "forecast endpoint")
        if record["selection_used_matured_blocks"] != min(index, config["history_blocks"]):
            raise ValueError("Unexpected matured-history count")


def base_rate(fit: dict, time: float) -> float:
    frame, degree = fit["frame"], fit["spec"]["phase_degree"]
    u = (time-frame["start"])/frame["span"]
    controls = fit["parameters"][:degree]
    if degree == 2:
        return (1-u)*controls[0]+u*controls[1]
    return (1-u)**2*controls[0]+2*u*(1-u)*controls[1]+u*u*controls[2]


def shared_lineage(record: dict, fit_id: str, fit: dict) -> dict:
    family, index = fit_id.rsplit(":candidate", 1)
    if family != fit["family"] or not family.startswith("shared_"):
        raise ValueError("Unexpected shared fit identifier")
    candidate_index = int(index)
    retained = record["search"]["retained_shared_pool_indices"]
    if candidate_index >= len(retained):
        raise ValueError("Shared fit candidate is absent from the retained alias pool")
    pool_index = retained[candidate_index]
    pool = {item["pool_index"]: item for item in record["search"]["ratio_prefits"]}
    prefit = pool[pool_index]
    if prefit["ratio"] != fit["spec"]["ratio"]:
        raise ValueError("Shared alias lineage ratio mismatch")
    return {"candidate_index": candidate_index, "pool_index": pool_index,
            "lineage": prefit["lineage"],
            "initial_frequency_as_serialized": prefit["initial_frequency"],
            "prefit_objective": prefit["prefit_objective"],
            "prefit_optimizer_success": prefit["optimizer_success"],
            "prefit_seed_retained": prefit["seed_retained"],
            "quadratic_seed_parameters": prefit["quadratic_parameters"],
            "cubic_seed_parameters": prefit["cubic_parameters"]}


def convergence(records: list[dict]) -> dict:
    final: dict[str, Counter] = {}
    inner: dict[str, Counter] = {}
    prefits: dict[str, Counter] = {}
    maximum = 0.0
    for record in records:
        aliases: dict[str, dict] = {}
        for fit in record["fits"].values():
            counts = final.setdefault(fit["family"], Counter())
            counts["stored_fit_records"] += 1
            counts["optimizer_nonsuccess_records"] += not fit["optimizer_success"]
            counts["seed_retained_records"] += bool(fit["seed_retained"])
            counts["rank_deficient_records"] += fit["rank"] < fit["columns"]
            maximum = max(maximum, fit["maximum_modeled_frequency"])
            for alias in fit["competing_validation_aliases"]:
                key = f"{fit['family']}:{alias['candidate_index']}"
                if key in aliases and aliases[key] != alias:
                    raise ValueError("Repeated inner-candidate receipt changed within an origin")
                aliases[key] = alias
        for key, alias in aliases.items():
            counts = inner.setdefault(key.split(":")[0], Counter())
            counts["candidate_records"] += 1
            counts["optimizer_nonsuccess_records"] += not alias["optimizer_success"]
            counts["seed_retained_records"] += bool(alias["seed_retained"])
        for prefit in record["search"]["ratio_prefits"]:
            counts = prefits.setdefault(prefit["lineage"], Counter())
            counts["prefit_records"] += 1
            counts["optimizer_nonsuccess_records"] += not prefit["optimizer_success"]
            counts["seed_retained_records"] += bool(prefit["seed_retained"])
    return {"counting_unit": "Final: unique fit_id per origin, not per lambda. Inner: family/candidate_index per origin. Prefits: serialized pool entry. These are record counts, not all optimizer attempts.",
            "final_fits": {key: dict(value) for key, value in final.items()},
            "inner_candidates": {key: dict(value) for key, value in inner.items()},
            "screening_prefits": {key: dict(value) for key, value in prefits.items()},
            "maximum_modeled_frequency_hz": maximum}


def summarize_experiment(experiment: dict, config: dict, path: Path, file_digest: str) -> dict:
    records = experiment["replay"]["records"]
    mature = [r for r in records if r["selection_used_matured_blocks"] >= config["minimum_history_blocks"]]
    saved = experiment["replay"]["summary"]
    if saved != experiment["summary"]:
        raise ValueError("Top-level and replay summaries differ")
    if saved["origins"] != len(records) or saved["mature_origins"] != len(mature):
        raise ValueError("Summary origin count differs from records")
    common = mean([r["baseline_selected_loss"] for r in mature])
    legacy = mean([r["legacy_mean_ar_selected_loss"] for r in mature])
    fixed = {name: mean([r["baseline_losses"][name] for r in mature]) for name in BASELINES}
    equal_number(common, saved["mature_baseline_selector_nmse"], "common baseline")
    equal_number(legacy, saved["mature_legacy_mean_ar_selector_nmse"], "legacy baseline")
    for name in BASELINES:
        equal_number(fixed[name], saved["mature_fixed_baseline_nmse"][name], name)
    policies = {}
    primary_key = f"{config['primary_complexity_weight']:g}"
    primary_alias_rows = []
    for weight in config["complexity_weights"]:
        key = f"{weight:g}"
        rows = [r["policies"][key] for r in mature]
        selected = mean([r["selected_loss"] for r in rows])
        baseline = mean([r["baseline_selected_loss"] for r in rows])
        model = {family: mean([r["losses"][family] for r in rows]) for family in FAMILIES}
        selections = Counter(row["selected"] for row in rows)
        states = Counter(row["predictive_evidence"]["outcome"] for row in rows)
        equal_number(selected, saved["policies"][key]["mature_selected_nmse"], f"lambda{key} selected")
        equal_number(baseline, saved["policies"][key]["mature_penalized_baseline_selector_nmse"], f"lambda{key} baseline")
        for family in FAMILIES:
            equal_number(model[family], saved["policies"][key]["mature_model_nmse"][family], f"lambda{key} {family}")
        if selections != Counter(saved["policies"][key]["mature_selections"]):
            raise ValueError("Saved family selection count differs from records")
        if states != Counter(saved["policies"][key]["mature_evidence_states"]):
            raise ValueError("Saved evidence-state count differs from records")
        ratio_counts = {family: Counter() for family in FAMILIES if family.startswith("shared_")}
        lineage_counts = {family: Counter() for family in ratio_counts}
        dense_counts: Counter = Counter()
        family_convergence = {family: Counter() for family in FAMILIES}
        complexity = {family: [] for family in FAMILIES}
        for record, row in zip(mature, rows):
            for family, fit_id in row["family_fits"].items():
                fit = record["fits"][fit_id]
                counts = family_convergence[family]
                counts["policy_family_fit_origins"] += 1
                counts["optimizer_nonsuccess_origins"] += not fit["optimizer_success"]
                counts["seed_retained_origins"] += bool(fit["seed_retained"])
                counts["rank_deficient_origins"] += fit["rank"] < fit["columns"]
                complexity[family].append(fit["full_complexity"]["normalized_complexity"])
                if family.startswith("shared_"):
                    ratio = ":".join(str(n) for n in fit["spec"]["ratio"])
                    lineage = shared_lineage(record, fit_id, fit)
                    ratio_counts[family][ratio] += 1
                    lineage_counts[family][lineage["lineage"]] += 1
                    if key == primary_key:
                        primary_alias_rows.append({"name": experiment["name"], "seed": experiment.get("seed"),
                            "origin": record["origin"], "time_seconds": record["time_seconds"],
                            "family": family, "fit_id": fit_id, "ratio": fit["spec"]["ratio"],
                            "selected_by_complete_selector": row["selected"] == family,
                            "base_rate_at_origin_hz": base_rate(fit, record["time_seconds"]),
                            "final_controls": fit["parameters"], "frame": fit["frame"],
                            "observed_base_cycles": fit["observed_base_cycles"],
                            "validation_loss": fit["validation_loss"],
                            "full_normalized_complexity": fit["full_complexity"]["normalized_complexity"],
                            "lineage": lineage})
                elif family == "periodic_3_0":
                    dense_counts[str(len(fit["spec"]["orders"][0]))] += 1
        policies[key] = {"complexity_weight": weight, "model_nmse": model,
            "selected_nmse": selected, "matched_baseline_selector_nmse": baseline,
            "selected_gain_vs_matched_baseline": gain(selected, baseline),
            "selected_gain_vs_common_baseline": gain(selected, common),
            "selected_gain_vs_legacy_baseline": gain(selected, legacy),
            "selections": dict(selections), "matched_baseline_selections": dict(Counter(r["baseline_selected"] for r in rows)),
            "evidence_states": dict(states),
            "all_origin_evidence_states": dict(Counter(r["policies"][key]["predictive_evidence"]["outcome"] for r in records)),
            "family_fit_ratio_counts": {family: dict(counts) for family, counts in ratio_counts.items()},
            "family_fit_alias_lineage_counts": {family: dict(counts) for family, counts in lineage_counts.items()},
            "periodic_harmonic_counts": dict(dense_counts),
            "family_fit_convergence": {family: dict(counts) for family, counts in family_convergence.items()},
            "mean_full_complexity_by_family": {family: mean(values) for family, values in complexity.items()}}
    return {"name": experiment["name"], "seed": experiment.get("seed"),
            "file": str(path), "sha256": file_digest, "all_origins": len(records), "mature_origins": len(mature),
            "common_baseline_selector_nmse": common, "legacy_mean_ar_selector_nmse": legacy,
            "fixed_baseline_nmse": fixed, "common_baseline_selections": dict(Counter(r["baseline_selected"] for r in mature)),
            "legacy_baseline_selections": dict(Counter(r["legacy_mean_ar_selected"] for r in mature)),
            "policies": policies, "convergence": convergence(records),
            "primary_policy_alias_records": primary_alias_rows,
            "observations": experiment["observations"],
            "replay_sha256": hashlib.sha256(canonical(experiment["replay"])).hexdigest(),
            "native_series": [{"origin": r["origin"], "time_seconds": r["time_seconds"],
                "forecast_end_seconds": r["forecast_end_seconds"],
                "common_baseline_loss": r["baseline_selected_loss"],
                "legacy_mean_ar_loss": r["legacy_mean_ar_selected_loss"],
                "fixed_baseline_losses": r["baseline_losses"],
                "policies": {key: {"selected": row["selected"], "selected_loss": row["selected_loss"],
                    "matched_baseline_selected": row["baseline_selected"],
                    "matched_baseline_loss": row["baseline_selected_loss"],
                    "evidence_state": row["predictive_evidence"]["outcome"]}
                    for key, row in r["policies"].items()}}
                for r in mature] if experiment.get("metadata", {}).get("kind") == "native_full_recording" else []}


def verify_source_snapshots(directory: Path, index: dict,
                            source_directory: Path | None) -> dict:
    verified = {}
    for name, relative in index["source_snapshots"].items():
        expected = index["source_sha256"][name]
        snapshot = contained_path(directory, relative)
        if snapshot.exists():
            actual = digest(snapshot)
            mode = "present_snapshot"
            if actual != expected:
                raise ValueError(f"Producer snapshot hash mismatch: {name}")
        else:
            if source_directory is None:
                raise ValueError(f"Producer snapshot is absent and no source directory was supplied: {name}")
            source = contained_path(source_directory, name)
            if not source.is_file():
                raise ValueError(f"Producer snapshot and pinned source file are both absent: {name}")
            actual = digest(source)
            mode = "absent_snapshot_verified_source_directory"
            if actual != expected:
                raise ValueError(f"Pinned source replacing absent snapshot has a hash mismatch: {name}")
        verified[name] = {"mode": mode, "sha256": actual}
    return verified


def read_run(directory: Path, scope: str, seed: int | None, protocol: dict | None,
             protocol_digest: str | None, incomplete: bool,
             source_directory: Path | None = None) -> tuple[list[dict], dict]:
    path = directory/"index.json"
    if not path.exists():
        if incomplete:
            return [], {"directory": str(directory), "scope": scope, "status": "missing"}
        raise ValueError(f"Required run is missing: {path}")
    index, index_digest = read_json(path)
    if index["schema"] != "nonlinear-rhythm-research-index/1":
        raise ValueError("Unexpected experiment-index schema")
    if not incomplete and (index["status"] != "completed" or not index.get("producer_sources_unchanged_during_run")):
        raise ValueError(f"Required run is incomplete or changed its producers: {path}")
    if index["status"] == "completed" and ("source_sha256_at_end" not in index or
                                             not index.get("producer_sources_unchanged_during_run")):
        raise ValueError("Completed run lacks an unchanged-source completion receipt")
    if index.get("source_sha256_at_end", index["source_sha256"]) != index["source_sha256"]:
        raise ValueError(f"Source hashes changed during the run: {path}")
    if index["truth_provided_to_replay"] or index["nominal_rate_matching_performed"]:
        raise ValueError("Unexpected truth/matching contract")
    if index["config_sha256"] != hashlib.sha256(canonical(index["config"])).hexdigest():
        raise ValueError("Index configuration digest mismatch")
    if protocol is not None:
        if index["config"] != protocol["config"] or index["source_sha256"] != protocol["source_sha256"]:
            raise ValueError(f"Run differs from frozen configuration/sources: {path}")
    elif scope != "development":
        raise ValueError("Held-out/native results require the frozen protocol even in preview mode")
    receipt = index["protocol"]
    if scope == "development":
        if index["seeds"] != [43] or index["run_kind"] not in ("unfrozen_development", "development_smoke", "frozen"):
            raise ValueError("Unexpected development run")
        if receipt is not None and (receipt["sha256"] != protocol_digest or not receipt["validated"]):
            raise ValueError("Development protocol receipt differs from the supplied freeze")
    elif receipt is None or receipt["sha256"] != protocol_digest or not receipt["validated"]:
        raise ValueError("Held-out/native run lacks a validated frozen-protocol receipt")
    if scope == "held_out" and index["seeds"] != [seed]:
        raise ValueError("Held-out directory contains an unexpected seed")
    if scope == "native_full":
        if index["native_scope"] != "full_recording" or index["native_evidence_sha256"] != protocol["native_evidence_sha256"]:
            raise ValueError("Native scope/input differs from the protocol")
    elif protocol is not None and (index["fixtures"] != protocol["fixtures"] or index["seconds"] != protocol["fixture_seconds"]):
        if not incomplete or index["run_kind"] != "development_smoke":
            raise ValueError("Synthetic scope differs from the frozen fixture menu")
    snapshot_verification = verify_source_snapshots(directory, index, source_directory)
    experiments, failures = [], []
    for entry in index["experiments"]:
        result_path = contained_path(directory, entry["file"])
        experiment, result_digest = read_json(result_path)
        if result_digest != entry["sha256"]:
            raise ValueError(f"Result hash mismatch: {result_path}")
        if experiment["status"] != "completed":
            if not incomplete:
                raise ValueError(f"A failed experiment must not be omitted: {result_path}")
            failures.append({"file": str(result_path), "status": experiment["status"], "error": experiment.get("error")})
            continue
        if experiment["schema"] != "nonlinear-rhythm-experiment/1":
            raise ValueError("Unexpected result schema")
        if experiment["name"] != entry["name"]:
            raise ValueError("Result identity differs from its index")
        if scope != "native_full" and (experiment["seed"] != seed or
                                         experiment["metadata"]["seed"] != seed or entry["seed"] != seed):
            raise ValueError("Synthetic result does not belong to its declared seed")
        if scope == "native_full" and (experiment["metadata"]["kind"] != "native_full_recording" or
                                       experiment["metadata"]["evidence_sha256"] != protocol["native_evidence_sha256"]):
            raise ValueError("Native result identity/input differs from the protocol")
        if experiment["config"] != index["config"] or experiment["source_sha256"] != index["source_sha256"]:
            raise ValueError("Result configuration/source differs from its index")
        if experiment["protocol"] != receipt or experiment["summary"] != entry["summary"]:
            raise ValueError("Result protocol/summary differs from its index")
        if experiment["truth_provided_to_replay"] or not experiment["input_arrays_unchanged_after_replay"]:
            raise ValueError("Result violates the archived-input contract")
        times = verify_input(directory, experiment)
        check_schedule(experiment, times, index["config"], incomplete)
        experiments.append(summarize_experiment(experiment, index["config"], result_path, result_digest))
    expected_names = ["native_full"] if scope == "native_full" else index["fixtures"]
    actual_names = [e["name"] for e in experiments]
    complete = index["status"] == "completed" and not failures and sorted(actual_names) == sorted(expected_names)
    if len(set(actual_names)) != len(actual_names):
        raise ValueError("Duplicate experiment identity in run")
    if not incomplete and (not complete or len(experiments) != index["requested_jobs"]):
        raise ValueError("Final summary requires every requested experiment")
    return experiments, {"directory": str(directory), "scope": scope, "seed": seed,
        "index_sha256": index_digest, "status": index["status"], "complete": complete,
        "protocol_receipt": receipt, "source_sha256": index["source_sha256"],
        "source_snapshot_verification": snapshot_verification,
        "config": index["config"], "experiments_read": len(experiments), "failures": failures,
        "all_result_and_input_hashes_verified": True, "development_protocol_receipt_optional": scope == "development"}


def merge_counts(rows: list[dict], key: str) -> dict:
    result: Counter = Counter()
    for row in rows:
        result.update(row[key])
    return dict(result)


def merge_nested_counts(rows: list[dict], key: str) -> dict:
    result: dict[str, Counter] = {}
    for row in rows:
        for name, counts in row[key].items():
            result.setdefault(name, Counter()).update(counts)
    return {name: dict(counts) for name, counts in result.items()}


def aggregate(experiments: list[dict], config: dict) -> dict:
    if not experiments:
        raise ValueError("Cannot aggregate an empty experiment group")
    count = sum(row["mature_origins"] for row in experiments)
    def weighted(values: list[tuple[float | None, int]]) -> float | None:
        if not count:
            return None
        if any(value is None and n for value, n in values):
            raise ValueError("Missing mature aggregate cannot be dropped")
        return math.fsum(value*n for value, n in values if value is not None)/count
    common = weighted([(r["common_baseline_selector_nmse"], r["mature_origins"]) for r in experiments])
    legacy = weighted([(r["legacy_mean_ar_selector_nmse"], r["mature_origins"]) for r in experiments])
    policies = {}
    for weight in config["complexity_weights"]:
        key = f"{weight:g}"
        rows = [r["policies"][key] for r in experiments]
        def average(field: str) -> float | None:
            return weighted([(r[field], e["mature_origins"]) for r, e in zip(rows, experiments)])
        selected, baseline = average("selected_nmse"), average("matched_baseline_selector_nmse")
        valid_seed_losses = [r["selected_nmse"] for r in rows if r["selected_nmse"] is not None]
        policies[key] = {"complexity_weight": weight,
            "model_nmse": {family: weighted([(r["model_nmse"][family], e["mature_origins"])
                                            for r, e in zip(rows, experiments)]) for family in FAMILIES},
            "selected_nmse": selected, "matched_baseline_selector_nmse": baseline,
            "selected_gain_vs_matched_baseline": gain(selected, baseline),
            "selected_gain_vs_common_baseline": gain(selected, common),
            "selected_gain_vs_legacy_baseline": gain(selected, legacy),
            "selected_nmse_seed_range": [min(valid_seed_losses), max(valid_seed_losses)] if valid_seed_losses else None,
            **{field: merge_counts(rows, field) for field in
               ("selections", "matched_baseline_selections", "evidence_states", "all_origin_evidence_states", "periodic_harmonic_counts")},
            **{field: merge_nested_counts(rows, field) for field in
               ("family_fit_ratio_counts", "family_fit_alias_lineage_counts", "family_fit_convergence")},
            "mean_full_complexity_by_family": {family: weighted([
                (r["mean_full_complexity_by_family"][family], e["mature_origins"])
                for r, e in zip(rows, experiments)]) for family in FAMILIES}}
    convergence_rows = [r["convergence"] for r in experiments]
    return {"experiments": len(experiments), "seeds": [r["seed"] for r in experiments],
        "all_origins": sum(r["all_origins"] for r in experiments), "mature_origins": count,
        "common_baseline_selector_nmse": common, "legacy_mean_ar_selector_nmse": legacy,
        "fixed_baseline_nmse": {name: weighted([(r["fixed_baseline_nmse"][name], r["mature_origins"])
                                                for r in experiments]) for name in BASELINES},
        "common_baseline_selections": merge_counts(experiments, "common_baseline_selections"),
        "legacy_baseline_selections": merge_counts(experiments, "legacy_baseline_selections"),
        "policies": policies,
        "convergence": {**{field: merge_nested_counts(convergence_rows, field) for field in
                            ("final_fits", "inner_candidates", "screening_prefits")},
                        "maximum_modeled_frequency_hz": max(r["maximum_modeled_frequency_hz"] for r in convergence_rows),
                        "counting_unit": convergence_rows[0]["counting_unit"]},
        "primary_policy_alias_records": [row for experiment in experiments for row in experiment["primary_policy_alias_records"]]}


def equivalent_checks(experiments: list[dict]) -> list[dict]:
    checks = []
    for seed in sorted({e["seed"] for e in experiments if e["seed"] is not None}):
        group = {e["name"]: e for e in experiments if e["seed"] == seed}
        if all(name in group for name in EQUIVALENT_NAMES):
            a, b = (group[name] for name in EQUIVALENT_NAMES)
            equal = a["observations"] == b["observations"] and a["replay_sha256"] == b["replay_sha256"]
            if not equal:
                raise ValueError("The exact narrative duplicate changed observations or inference")
            checks.append({"seed": seed, "observations_and_complete_replay_equal": True})
    return checks


def scientific_figures(summary: dict, directory: Path) -> list[dict]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, TwoSlopeNorm
    from matplotlib.patches import Rectangle

    directory.mkdir(parents=True, exist_ok=True)
    preview = summary["status"] != "complete"
    data = summary["held_out"] or summary["development"]
    split = "Held-out" if summary["held_out"] else "Development preview"
    keys = [key for key in LABELS if key != EQUIVALENT_NAMES[1] and key in data and data[key]["mature_origins"]]
    primary = f"{summary['config']['primary_complexity_weight']:g}"
    weights = [f"{w:g}" for w in summary["config"]["complexity_weights"]]
    artifacts = []
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.facecolor": "white", "font.family": "DejaVu Sans"})

    def save(fig, stem: str, description: str) -> None:
        if preview:
            fig.text(.995, .995, "INCOMPLETE PREVIEW", ha="right", va="top", color="#9a3825", weight="bold", fontsize=10)
        for suffix in ("png", "pdf"):
            path = directory/f"{stem}.{suffix}"
            fig.savefig(path, dpi=190, bbox_inches="tight")
            artifacts.append({"file": str(path), "sha256": digest(path), "description": description})
        plt.close(fig)

    if keys:
        counts = sorted({data[key]["mature_origins"] for key in keys})
        count_note = (f"{counts[0]} mature forecast blocks per row" if len(counts) == 1 else
                      f"{counts[0]}–{counts[-1]} mature forecast blocks per row in this preview")
        columns = FAMILIES[:-1]
        values = np.asarray([[data[key]["policies"][primary]["model_nmse"][family] for family in columns]
                             + [data[key]["common_baseline_selector_nmse"]] for key in keys])
        positive = values[values > 0]
        norm = LogNorm(vmin=max(float(positive.min())*.85, 1e-6), vmax=max(float(values.max())*1.03, 1e-5))
        fig, ax = plt.subplots(figsize=(13.2, max(5.5, .47*len(keys)+2.1)))
        im = ax.imshow(np.maximum(values, 1e-12), aspect="auto", cmap="magma_r", norm=norm)
        ax.set_xticks(range(9), [FAMILY_LABELS[f] for f in columns]+["Common\nbaseline"])
        ax.set_yticks(range(len(keys)), [LABELS[key] for key in keys])
        for i in range(len(keys)):
            for j in range(9):
                ax.text(j, i, f"{values[i,j]:.3f}", ha="center", va="center", fontsize=8.5,
                        color="white" if norm(max(values[i,j], 1e-12)) > .55 else "#151515")
        ax.axvline(3.5, color="white", lw=2)
        ax.axvline(7.5, color="white", lw=2)
        ax.set_title(f"{split}: matched timing and waveform families (λ = {primary})", loc="left", weight="bold", pad=16)
        fig.colorbar(im, ax=ax, fraction=.035, pad=.025).set_label("Raw forecast NMSE; lower is better")
        fig.text(.015, .015, "Q: quadratic phase. C: cubic phase. Static/affine refer to Fourier coefficients. Common baseline selects mean, AR, or trend using raw past losses.\n"+count_note+"; equal block weights. The exact narrative duplicate is omitted. These are predictive representations, not clock labels.", fontsize=8.8)
        fig.tight_layout(rect=(0, .065, 1, .98))
        save(fig, "nonlinear-factorial-forecast-errors", "Primary frozen lambda; eight crossed families and a common unpenalized causal baseline.")

        sensitivity_rows = [(LABELS[key], data[key]) for key in keys]
        if summary["native_full"] is not None:
            sensitivity_rows.append(("Schism / full recording", summary["native_full"]))
        selected = np.asarray([[row["policies"][weight]["selected_nmse"]/row["common_baseline_selector_nmse"]
                                for weight in weights] for _, row in sensitivity_rows])
        restricted = np.asarray([[row["policies"][weight]["matched_baseline_selector_nmse"]/row["common_baseline_selector_nmse"]
                                  for weight in weights] for _, row in sensitivity_rows])
        logs = np.log2(np.maximum(np.concatenate((selected.ravel(), restricted.ravel())), 1e-12))
        span = max(1.0, float(np.max(np.abs(logs))))
        color_norm = TwoSlopeNorm(vmin=-span, vcenter=0.0, vmax=span)
        fig, axes = plt.subplots(1, 2, figsize=(12.1, max(5.5, .43*len(sensitivity_rows)+2.0)), sharey=True)
        for ax, values, title in zip(axes, (selected, restricted), ("Complete selector", "λ-matched baseline selector")):
            im = ax.imshow(np.log2(np.maximum(values, 1e-12)), aspect="auto", cmap="RdBu_r", norm=color_norm)
            for i in range(len(sensitivity_rows)):
                for j in range(len(weights)):
                    ax.text(j, i, f"{values[i,j]:.2f}×", ha="center", va="center", fontsize=9,
                            color="white" if abs(math.log2(max(values[i,j], 1e-12))) > .60*span else "#151515")
            ax.set_xticks(range(len(weights)), weights)
            ax.set_xlabel("Frozen complexity weight λ")
            ax.set_title(title, weight="bold", pad=10)
            ax.add_patch(Rectangle((weights.index(primary)-.5, -.5), 1, len(sensitivity_rows),
                                   fill=False, ec="#181818", lw=1.3, linestyle="--"))
            if summary["native_full"] is not None:
                ax.axhline(len(sensitivity_rows)-1.5, color="black", lw=1.2)
        axes[0].set_yticks(range(len(sensitivity_rows)), [label for label, _ in sensitivity_rows])
        fig.suptitle(f"{split}: complexity preference changes actual forecast error", x=.015, ha="left", weight="bold", fontsize=13)
        fig.text(.015, .015, "Every cell is raw future NMSE divided by the same unpenalized mean/AR/trend selector. 1× means equal error; lower is better.\nThe dashed column is the predeclared primary λ. No λ is selected from these results. Native audio is one known recording, not another synthetic replicate.", fontsize=8.8)
        fig.subplots_adjust(left=.35, right=.94, bottom=.13, top=.90, wspace=.18)
        color_ax = fig.add_axes([.955, .25, .015, .52])
        colorbar = fig.colorbar(im, cax=color_ax)
        ticks = sorted(set([0.0]+[float(x) for x in (-3, -2, -1, 1, 2, 3) if -span <= x <= span]))
        colorbar.set_ticks(ticks, labels=[f"{2**x:g}×" for x in ticks])
        colorbar.set_label("Loss relative to common baseline")
        save(fig, "nonlinear-complexity-sensitivity", "All fixed lambda policies; actual loss of complete and restricted baseline selectors against one common reference.")

    series = summary["native_full_series"]
    if series:
        times = np.asarray([row["time_seconds"] for row in series])
        n = np.arange(1, len(series)+1)
        fig, axes = plt.subplots(2, 1, figsize=(12.5, 8.5), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
        curves = (([r["policies"][primary]["selected_loss"] for r in series], "Complete selector", "#b64c2e", "-"),
                  ([r["policies"][primary]["matched_baseline_loss"] for r in series], "λ-matched mean/AR/trend", "#6b63a7", "-"),
                  ([r["common_baseline_loss"] for r in series], "Unpenalized mean/AR/trend", "#267e8b", "--"),
                  ([r["legacy_mean_ar_loss"] for r in series], "Legacy mean/AR", "#62676c", ":"))
        for values, label, color, style in curves:
            axes[0].plot(times, np.cumsum(values)/n, label=label, color=color, linestyle=style, lw=1.8)
        axes[0].set_ylabel("Cumulative mean raw forecast NMSE")
        axes[0].set_title(f"Schism: full-recording forecast comparison (λ = {primary})", loc="left", weight="bold", pad=13)
        axes[0].legend(frameon=False, ncol=2, fontsize=9)
        axes[0].grid(alpha=.20)
        categories = (*BASELINES, *FAMILIES)
        labels = [name.upper() if name == "ar" else name.title() if name in BASELINES else FAMILY_LABELS[name].replace("\n", " ") for name in categories]
        palette = {"mean": "#72777c", "ar": "#267e8b", "trend": "#4b939e"}
        for i, name in enumerate(categories):
            mask = np.asarray([r["policies"][primary]["selected"] == name for r in series])
            color = palette[name] if name in palette else "#935a9d" if name.startswith("separate") else "#c77c37" if name.startswith("shared") else "#ba4e57"
            axes[1].scatter(times[mask], np.full(int(mask.sum()), i), s=13, color=color)
        axes[1].set_yticks(range(len(categories)), labels, fontsize=8.5)
        axes[1].invert_yaxis()
        axes[1].set_xlabel("Forecast origin in recording (seconds)")
        axes[1].set_ylabel("Issued family")
        axes[1].grid(axis="x", alpha=.20)
        axes[1].set_xlim(0, max(405.0, float(times[-1])+2))
        fig.text(.015, .012, f"{len(series)} mature forecast blocks. Model choices precede their scored future observations. Structural costs influence selection; the plotted losses contain no penalty.\nOne known recording; these results do not identify causal coupling or unique musical meter.", fontsize=8.8)
        fig.tight_layout(rect=(0, .06, 1, .99))
        save(fig, "nonlinear-native-cumulative-error", "Full native recording: primary complete selector, three reference baselines, and issued families.")
    return artifacts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis_directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--source-directory", type=Path, default=Path(__file__).resolve().parent,
                        help="Pinned sources checked against the protocol; also replace absent listed snapshots after exact hash verification")
    parser.add_argument("--development-directory", default="development-v3")
    parser.add_argument("--heldout-directory-pattern", default="heldout-{seed}")
    parser.add_argument("--native-directory", default="native-full")
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--figures", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserving existing summary; choose a new output filename")
    if args.figures is not None and args.figures.exists() and any(args.figures.iterdir()):
        parser.error("Preserving existing figures; choose a new or empty figure directory")
    protocol_path = args.protocol or args.source_directory/"nonlinear-rhythm-protocol.json"
    protocol, protocol_digest = read_json(protocol_path) if protocol_path.exists() else (None, None)
    if protocol is None and not args.allow_incomplete:
        parser.error("Final output requires the frozen protocol")
    verified_sources = {}
    if protocol is not None:
        if protocol["schema"] != "nonlinear-rhythm-frozen-protocol/1" or protocol["held_out_seeds"] != list(HELD_OUT_SEEDS) or protocol["development_seeds"] != [43]:
            raise ValueError("Unexpected frozen scope or protocol schema")
        for field in ("source_sha256", "verification_source_sha256"):
            for name, expected in protocol.get(field, {}).items():
                actual = digest(contained_path(args.source_directory, name))
                if actual != expected:
                    raise ValueError(f"Current pinned source differs from protocol: {name}")
                verified_sources[name] = actual
    development, development_receipt = read_run(args.analysis_directory/args.development_directory,
        "development", 43, protocol, protocol_digest, args.allow_incomplete, args.source_directory)
    heldout, receipts = [], [development_receipt]
    for seed in HELD_OUT_SEEDS:
        rows, receipt = read_run(args.analysis_directory/args.heldout_directory_pattern.format(seed=seed),
            "held_out", seed, protocol, protocol_digest, args.allow_incomplete, args.source_directory)
        heldout.extend(rows)
        receipts.append(receipt)
    native, receipt = read_run(args.analysis_directory/args.native_directory,
        "native_full", None, protocol, protocol_digest, args.allow_incomplete, args.source_directory)
    receipts.append(receipt)
    if protocol is not None:
        config, fixture_names = protocol["config"], protocol["fixtures"]
    else:
        if not development:
            raise ValueError("An unfrozen preview needs at least one completed development fixture")
        config = development_receipt["config"]
        fixture_names = list(LABELS)
    complete = all(receipt.get("complete", False) for receipt in receipts) and protocol is not None
    if not args.allow_incomplete and (not complete or len(heldout) != 48 or len(native) != 1):
        raise ValueError("Final output requires 48 held-out fixtures, complete development, and full native")
    groups = lambda rows: {name: aggregate([row for row in rows if row["name"] == name], config)
                           for name in fixture_names if any(row["name"] == name for row in rows)}
    summary = {"schema": "nonlinear-rhythm-research-summary/1",
        "status": "complete" if complete and not args.allow_incomplete else "incomplete_preview",
        "protocol_sha256": protocol_digest, "protocol_file": protocol_path.name,
        "config": config, "held_out_seeds": list(HELD_OUT_SEEDS), "development_seeds": [43],
        "summarizer_sha256": digest(Path(__file__)), "verified_source_sha256": verified_sources,
        "run_receipts": receipts, "held_out_experiments": len(heldout),
        "development": groups(development), "held_out": groups(heldout),
        "native_full": aggregate(native, config) if native else None,
        "native_full_series": native[0]["native_series"] if native else [],
        "equivalent_narrative_checks": equivalent_checks(development+heldout),
        "experiment_artifacts": [{key: row[key] for key in ("name", "seed", "file", "sha256", "all_origins", "mature_origins")}
                                 for row in development+heldout+native],
        "interpretation": "Equal weight per mature forecast origin. Lambda is predeclared, not selected here. Paired fixtures, overlapping histories, and one known recording are not independent statistical trials. No calibrated probabilities or causal-label accuracy are reported.",
        "loss_convention": "All reported NMSE values are raw future prediction losses, without a structural penalty. Lambda changes inner candidate and subsequent causal family selection.",
        "baseline_conventions": {"matched": "Mean/AR/trend selector using the same lambda and past penalized scores as the complete selector",
                                 "common": "Unpenalized causal mean/AR/trend selector shared by every policy",
                                 "legacy": "Unpenalized causal mean/AR selector shared by every policy"},
        "alias_scope": "Ratio and lineage counts describe the chosen fit within each shared family at each mature origin. Primary-policy detailed rows additionally flag whether the complete selector issued that family. These are representation choices, not recovered instrument roles.",
        "nominal_rate_matching_performed": False}
    if args.figures:
        summary["figures"] = scientific_figures(summary, args.figures)
    for receipt in summary["run_receipts"]:
        receipt["directory"] = portable_path(receipt["directory"], args.analysis_directory)
        for failure in receipt.get("failures", []):
            failure["file"] = portable_path(failure["file"], args.analysis_directory)
    for artifact in summary["experiment_artifacts"]+summary.get("figures", []):
        artifact["file"] = portable_path(artifact["file"], args.analysis_directory)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        handle.write(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False)+"\n")
    print(json.dumps({"status": summary["status"], "output": str(args.output),
                      "held_out_experiments": len(heldout), "development_experiments": len(development),
                      "native_experiments": len(native), "figures": len(summary.get("figures", []))}))


if __name__ == "__main__":
    main()
