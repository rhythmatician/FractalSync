#!/usr/bin/env python3
"""Compare the retained legacy baselines across the two recording experiments.

No inference code is imported. Numeric equality is exact, with no tolerance or
rounding reconciliation. The earlier result stores mean/AR losses at all origins
and its restricted selector choices only at mature origins; both scopes are
reported explicitly. A failed comparison still writes its diagnostic receipt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare_outputs(
    previous: dict, current: dict, expected_origins: int = 196,
    expected_mature: int = 193, expected_aggregate: float = 1.1869144046538398,
) -> dict:
    mismatches = []

    def check(field: str, old, new) -> None:
        if old != new:
            mismatches.append({"field": field, "previous": old, "current": new})

    check("previous_status", "completed", previous["status"])
    check("current_status", "completed", current["status"])
    check("times_array_record", previous["times"], current["times"])
    check("observations_array_record", previous["observations"], current["observations"])
    old_records = previous["replay"]["records"]
    new_records = current["replay"]["records"]
    check("previous_origin_count", expected_origins, len(old_records))
    check("current_origin_count", expected_origins, len(new_records))
    check("previous_distinct_origin_count", len(old_records), len({r["origin"] for r in old_records}))
    check("current_distinct_origin_count", len(new_records), len({r["origin"] for r in new_records}))
    schedule_fields = ("origin", "time_seconds", "forecast_end_seconds", "selection_used_matured_blocks")
    loss_deltas = {"mean": [], "ar": []}
    forecast_deltas = {"mean": [], "ar": []}
    for index, (old, new) in enumerate(zip(old_records, new_records)):
        for field in schedule_fields:
            check(f"origin_position[{index}].{field}", old[field], new[field])
        for family in ("mean", "ar"):
            old_loss, new_loss = old["losses"][family], new["baseline_losses"][family]
            check(f"origin_position[{index}].{family}_loss", old_loss, new_loss)
            loss_deltas[family].append(abs(old_loss - new_loss))
            old_forecast = np.asarray(old["baseline_forecasts"][family], dtype=np.float64)
            new_forecast = np.asarray(new["baseline_forecasts"][family], dtype=np.float64)
            if family == "mean" and old_forecast.ndim == 1:
                # The earlier schema stores one constant mean vector; expand
                # that vector over its archived AR forecast block's shape.
                old_forecast = np.broadcast_to(old_forecast, np.asarray(old["baseline_forecasts"]["ar"]).shape)
            check(f"origin_position[{index}].{family}_forecast_shape", list(old_forecast.shape), list(new_forecast.shape))
            if old_forecast.shape == new_forecast.shape:
                check(f"origin_position[{index}].{family}_forecast_values_equal", True, bool(np.array_equal(old_forecast, new_forecast)))
                forecast_deltas[family].append(float(np.max(np.abs(old_forecast - new_forecast))))

    old_selector = previous["matched_forecasts"]["baseline_only_selector_records"]
    new_by_origin = {record["origin"]: record for record in new_records}
    check("previous_mature_selector_count", expected_mature, len(old_selector))
    check("previous_reported_mature_count", expected_mature, previous["matched_forecasts"]["mature_origins"])
    check("current_reported_mature_count", expected_mature, current["summary"]["mature_origins"])
    current_losses = []
    for row in old_selector:
        origin = row["origin"]
        if origin not in new_by_origin:
            mismatches.append({"field": f"mature_origin[{origin}]", "previous": "present", "current": "missing"})
            continue
        new = new_by_origin[origin]
        check(f"mature_origin[{origin}].selected", row["selected"], new["legacy_mean_ar_selected"])
        check(f"mature_origin[{origin}].selected_loss", row["loss"], new["legacy_mean_ar_selected_loss"])
        current_losses.append(new["legacy_mean_ar_selected_loss"])
        selected = new["legacy_mean_ar_selected"]
        if selected not in ("mean", "ar"):
            mismatches.append({"field": f"mature_origin[{origin}].restricted_choice",
                               "previous": ["mean", "ar"], "current": selected})
        else:
            check(f"mature_origin[{origin}].saved_loss_matches_chosen_baseline",
                  new["baseline_losses"][selected], new["legacy_mean_ar_selected_loss"])

    old_reported = previous["matched_forecasts"]["mature_baseline_only_selector_nmse"]
    new_reported = current["summary"]["mature_legacy_mean_ar_selector_nmse"]
    old_computed = float(np.mean([row["loss"] for row in old_selector])) if old_selector else None
    new_computed = float(np.mean(current_losses)) if current_losses else None
    check("aggregate_previous_matches_requested_anchor", expected_aggregate, old_reported)
    check("aggregate_current_matches_requested_anchor", expected_aggregate, new_reported)
    check("aggregate_previous_reported_vs_saved_losses", old_reported, old_computed)
    check("aggregate_current_reported_vs_saved_losses", new_reported, new_computed)
    check("aggregate_previous_vs_current", old_reported, new_reported)
    return {
        "schema": "nonlinear-native-legacy-baseline-comparison/1",
        "status": "passed" if not mismatches else "failed",
        "rule": "Exact scalar and array-receipt equality; no tolerance or rounding reconciliation",
        "scope": "Mean/AR complete forecasts and losses at every origin; legacy restricted-selector choices/losses at previously archived mature origins",
        "schema_difference": "The previous constant mean vector is broadcast across its archived AR block; forecast_first/forecast_last are waveform prediction dictionaries and are outside this baseline comparison",
        "warming_scope": "The prior baseline-only selector does not archive its first three warming choices; none are inferred here",
        "expected_origin_count": expected_origins, "expected_mature_count": expected_mature,
        "previous_origin_count": len(old_records), "current_origin_count": len(new_records),
        "compared_origin_pairs": min(len(old_records), len(new_records)),
        "compared_mature_selector_records": len(current_losses),
        "maximum_absolute_loss_difference": {family: max(values, default=0.0) for family, values in loss_deltas.items()},
        "maximum_absolute_forecast_difference": {family: max(values, default=0.0) for family, values in forecast_deltas.items()},
        "legacy_aggregate_nmse": {"requested_anchor": expected_aggregate,
                                  "previous_reported": old_reported, "current_reported": new_reported,
                                  "previous_computed": old_computed, "current_computed": new_computed},
        "mismatch_count": len(mismatches), "mismatches": mismatches,
        "numpy_version": np.__version__,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh receipt path; prior comparisons are preserved")
    previous = json.loads(args.previous.read_text())
    current = json.loads(args.current.read_text())
    receipt = compare_outputs(previous, current)
    receipt["previous_result"] = {"file": args.previous.name, "sha256": file_hash(args.previous)}
    receipt["current_result"] = {"file": args.current.name, "sha256": file_hash(args.current)}
    receipt["comparison_source_sha256"] = file_hash(Path(__file__))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        handle.write(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"receipt": str(args.output.resolve()), "status": receipt["status"],
                      "mismatch_count": receipt["mismatch_count"],
                      "maximum_absolute_loss_difference": receipt["maximum_absolute_loss_difference"],
                      "legacy_aggregate_nmse": receipt["legacy_aggregate_nmse"]}))
    if receipt["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
