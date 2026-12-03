#!/usr/bin/env python3
"""Copy aggregate research results without per-origin records; never refit or reselect."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


GROUP_FIELDS = (
    "experiments", "seeds", "all_origins", "mature_origins",
    "common_baseline_selector_nmse", "legacy_mean_ar_selector_nmse",
    "fixed_baseline_nmse", "common_baseline_selections", "legacy_baseline_selections",
)
POLICY_FIELDS = (
    "model_nmse", "selected_nmse", "matched_baseline_selector_nmse",
    "selected_gain_vs_matched_baseline", "selected_gain_vs_common_baseline",
    "selected_gain_vs_legacy_baseline", "selected_nmse_seed_range",
    "selections", "matched_baseline_selections", "evidence_states",
    "periodic_harmonic_counts", "family_fit_ratio_counts",
)


def aggregate(group: dict) -> dict:
    result = {key: group[key] for key in GROUP_FIELDS}
    result["policies"] = {
        weight: {key: policy[key] for key in POLICY_FIELDS}
        for weight, policy in group["policies"].items()
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.input.read_bytes()
    source = json.loads(raw)
    if source["schema"] != "nonlinear-rhythm-research-summary/1" or source["status"] != "complete":
        raise ValueError("A complete nonlinear-rhythm-research-summary/1 is required")
    result = {key: source[key] for key in (
        "status", "protocol_file", "protocol_sha256", "verified_source_sha256",
        "summarizer_sha256", "config", "development_seeds", "held_out_seeds",
        "held_out_experiments", "loss_convention", "baseline_conventions",
        "alias_scope", "interpretation", "nominal_rate_matching_performed",
        "equivalent_narrative_checks", "figures",
    )}
    result["schema"] = "nonlinear-rhythm-aggregate-summary/1"
    result["full_summary"] = {
        "file": args.input.name,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "archive": "nonlinear-clock-model-research.zip",
        "omitted_here": ["per-origin aliases", "native timeline", "inner convergence details", "run receipts"],
    }
    result["compactor_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for split in ("development", "held_out"):
        result[split] = {name: aggregate(group) for name, group in source[split].items()}
    result["native_full"] = aggregate(source["native_full"])
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
