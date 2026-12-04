#!/usr/bin/env python3
"""Correct a post-hoc rate-matching tie without refitting frozen forecasts.

The original summed absolute log-rate cost can tie. Breaking such ties by input
order makes the reported maximum relative error depend on arbitrary source
labels. This scorer uses a canonical physical-pair tie-break and preserves all
frozen replay files. It imports neither fixture generation nor model inference.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


RULE = (
    "Minimize (sum absolute log-rate error, maximum absolute log-rate error, "
    "sorted (truth_rate, matched_estimate) pairs) over both source permutations"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_rate_error(estimated: list[float], truth: list[float]) -> dict:
    if len(estimated) != 2 or len(truth) != 2:
        raise ValueError("Exactly two estimated and true rates required")
    if any(not math.isfinite(x) or x <= 0 for x in [*estimated, *truth]):
        raise ValueError("Rates must be finite and positive")

    def key(permutation: tuple[int, int]) -> tuple[float, float, tuple[tuple[float, float], ...]]:
        matched = [estimated[permutation[i]] for i in range(2)]
        errors = [abs(math.log(matched[i] / truth[i])) for i in range(2)]
        physical_pairs = tuple(sorted((truth[i], matched[i]) for i in range(2)))
        return sum(errors), max(errors), physical_pairs

    permutation = min(((0, 1), (1, 0)), key=key)
    matched = [estimated[permutation[i]] for i in range(2)]
    errors = [abs(matched[i] - truth[i]) / truth[i] for i in range(2)]
    return {
        "estimated_rates_hz": list(estimated), "truth_rates_hz": list(truth),
        "estimate_indices_in_truth_order": list(permutation),
        "absolute_relative_errors": errors, "maximum_relative_error": max(errors),
        "both_within_2pct": max(errors) <= .02, "both_within_5pct": max(errors) <= .05,
    }


def physical_pairs(score: dict) -> list[tuple[float, float]]:
    return sorted((score["truth_rates_hz"][i],
                   score["estimated_rates_hz"][score["estimate_indices_in_truth_order"][i]])
                  for i in range(2))


def verify_permutations(estimated: list[float], truth: list[float]) -> bool:
    reference = canonical_rate_error(estimated, truth)
    for ep, tp in itertools.product(((0, 1), (1, 0)), repeat=2):
        score = canonical_rate_error([estimated[i] for i in ep], [truth[i] for i in tp])
        if physical_pairs(score) != physical_pairs(reference):
            return False
        for key in ("maximum_relative_error", "both_within_2pct", "both_within_5pct"):
            if score[key] != reference[key]:
                return False
    return True


def finite_summary(values: list[float]) -> dict:
    finite = np.asarray([x for x in values if math.isfinite(x)], dtype=np.float64)
    return {"count": len(values), "finite_count": len(finite),
            "minimum": float(np.min(finite)) if len(finite) else None,
            "median": float(np.median(finite)) if len(finite) else None,
            "mean": float(np.mean(finite)) if len(finite) else None,
            "maximum": float(np.max(finite)) if len(finite) else None}


def corrected_truth_scores(original: dict) -> tuple[dict, dict]:
    corrected = {key: value for key, value in original.items() if key not in ("records", "summary", "matching_rule")}
    corrected["matching_rule"] = RULE
    corrected["matching_version"] = "canonical-rate-permutation/2"
    records = []
    changes = []
    maximum_changed = assignment_changed = pass_2_changed = pass_5_changed = 0
    pass_2_delta = pass_5_delta = total = 0
    for row in original["records"]:
        families = {}
        for family, old in row["families"].items():
            estimated, truth = old["estimated_rates_hz"], old["truth_rates_hz"]
            new = canonical_rate_error(estimated, truth)
            if not verify_permutations(estimated, truth):
                raise AssertionError("Corrected physical pairs must be invariant under both input permutations")
            families[family] = new
            total += 1
            changed_max = old["maximum_relative_error"] != new["maximum_relative_error"]
            changed_assignment = old["estimate_indices_in_truth_order"] != new["estimate_indices_in_truth_order"]
            delta_2 = int(new["both_within_2pct"]) - int(old["both_within_2pct"])
            delta_5 = int(new["both_within_5pct"]) - int(old["both_within_5pct"])
            maximum_changed += changed_max
            assignment_changed += changed_assignment
            pass_2_changed += bool(delta_2)
            pass_5_changed += bool(delta_5)
            pass_2_delta += delta_2
            pass_5_delta += delta_5
            if changed_max or changed_assignment or delta_2 or delta_5:
                changes.append({
                    "origin": row["origin"], "family": family,
                    "old_assignment": old["estimate_indices_in_truth_order"],
                    "new_assignment": new["estimate_indices_in_truth_order"],
                    "old_maximum_relative_error": old["maximum_relative_error"],
                    "new_maximum_relative_error": new["maximum_relative_error"],
                    "within_2pct_pass_delta": delta_2, "within_5pct_pass_delta": delta_5,
                })
        records.append({key: value for key, value in row.items() if key != "families"} | {"families": families})
    summary = {}
    for family in sorted({name for row in records for name in row["families"]}):
        rows = [row["families"][family] for row in records]
        summary[family] = {
            "origins": len(rows),
            "maximum_relative_error": finite_summary([row["maximum_relative_error"] for row in rows]),
            "both_within_2pct_count": sum(row["both_within_2pct"] for row in rows),
            "both_within_5pct_count": sum(row["both_within_5pct"] for row in rows),
        }
    corrected["records"] = records
    corrected["summary"] = summary
    audit = {
        "pair_rate_rows": total, "assignment_changed_rows": assignment_changed,
        "maximum_relative_error_changed_rows": maximum_changed,
        "within_2pct_pass_changed_rows": pass_2_changed, "within_5pct_pass_changed_rows": pass_5_changed,
        "within_2pct_pass_count_delta": pass_2_delta, "within_5pct_pass_count_delta": pass_5_delta,
        "all_truth_and_estimate_permutations_verified": True, "changes": changes,
    }
    return corrected, audit


def rescore_runs(run_directories: list[Path], protocol_path: Path) -> dict:
    protocol = json.loads(protocol_path.read_text())
    experiments = []
    indices = []
    names_seen: set[tuple[int, str]] = set()
    for directory in run_directories:
        index_path = directory / "index.json"
        index = json.loads(index_path.read_text())
        if index["status"] != "completed" or index["config"] != protocol["config"]:
            raise ValueError(f"Incomplete or differently configured run: {directory}")
        for name, digest in index["source_sha256"].items():
            if digest != protocol["source_sha256"][name] or sha256(directory / "source-snapshot" / name) != digest:
                raise ValueError("Frozen producer hashes do not match protocol/snapshot")
        indices.append({"directory_name": directory.name, "index_sha256": sha256(index_path), "seeds": index["seeds"]})
        for entry in index["experiments"]:
            path = directory / entry["file"]
            output = json.loads(path.read_text())
            identity = (output["seed"], output["name"])
            if identity in names_seen:
                raise ValueError(f"Duplicate frozen fixture output: {identity}")
            names_seen.add(identity)
            if output["status"] != "completed" or output["config"] != protocol["config"]:
                raise ValueError("Only completed frozen outputs may be rescored")
            corrected, audit = corrected_truth_scores(output["truth_scores"])
            experiments.append({
                "seed": output["seed"], "name": output["name"],
                "old_result_file": f"{directory.name}/{path.name}",
                "old_result_sha256": sha256(path),
                "old_result_replay_canonical_json_sha256": hashlib.sha256(json.dumps(
                    output["replay"], sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                "old_summary": output["truth_scores"]["summary"],
                "corrected_truth_scores": corrected, "correction_audit": audit,
            })
    count_keys = ("pair_rate_rows", "assignment_changed_rows", "maximum_relative_error_changed_rows",
                  "within_2pct_pass_changed_rows", "within_5pct_pass_changed_rows",
                  "within_2pct_pass_count_delta", "within_5pct_pass_count_delta")
    totals = {key: sum(e["correction_audit"][key] for e in experiments) for key in count_keys}
    return {
        "schema": "mixed-rhythm-posthoc-rate-correction/2",
        "reason": "Equal summed absolute log-rate costs were previously broken by arbitrary estimate order",
        "scope": "Nominal latent-rate diagnostic only; no refitting, forecast, adaptive selection or predictive-state change",
        "disclosure": "Correction performed after inspecting all frozen experiments; no estimator parameter or candidate-menu tuning",
        "superseded_original_fields": ["truth_scores"],
        "original_files_unchanged": True, "matching_rule": RULE,
        "correction_source_sha256": sha256(Path(__file__)),
        "frozen_protocol_sha256": sha256(protocol_path), "run_indices": indices,
        "experiment_count": len(experiments), "totals": totals,
        "all_truth_and_estimate_permutations_verified": True,
        "nominal_alias_caution": "Valid alternative rate scales can still fail a nominal latent-rate comparison",
        "experiments": experiments,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, action="append", required=True)
    parser.add_argument("--protocol", type=Path, default=Path(__file__).with_name("mixed-rhythm-protocol.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = rescore_runs(args.run_directory, args.protocol)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(args.output)
    print(json.dumps({"output": str(args.output.resolve()), "experiment_count": result["experiment_count"],
                      "totals": result["totals"]}))


if __name__ == "__main__":
    main()
