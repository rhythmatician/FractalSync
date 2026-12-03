"""Present offline metric-audition measurements; never evaluates choreography.

Usage: python scripts/project/metric-validation-report.py ANALYSIS_JSON OUTPUT_DIR --manifest AUDITIONS_JSON
Requires NumPy and Matplotlib in addition to the analysis JSON.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROUTES = (
    ("cardioid-reference", "Original boundary approach"),
    ("cardioid-oblique", "Interior oblique move"),
    ("cardioid-upper-horizontal", "Upper horizontal move"),
    ("cardioid-left-vertical", "Left vertical move"),
    ("bulb-interior-chord", "Period-two bulb: interior chord"),
    ("bulb-outward", "Period-two bulb: outward move"),
)
COLORS = {"shore": "#2878B5", "sensitivity": "#D4771D"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    raw = args.analysis.read_bytes()
    report = json.loads(raw)
    if report["format"] != "fractalsync-metric-image-timing-diagnostic" or report["version"] != 1:
        raise ValueError("Expected the metric image-timing diagnostic report.")
    by_id = {Path(pair["source_html"]).stem: pair for pair in report["results"]}
    if len(by_id) != len(report["results"]):
        raise ValueError("Duplicate candidate IDs in the analysis report.")
    manifest_bytes = args.manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["format"] != "fractalsync-metric-validation-presentations" or manifest["version"] != 1:
        raise ValueError("Expected the native validation presentation manifest.")
    expected_ids = [entry["id"] for entry in manifest["auditions"]]
    if len(set(expected_ids)) != len(expected_ids) or len(expected_ids) != manifest["audition_count"]:
        raise ValueError("Inconsistent or duplicate candidate IDs in the presentation manifest.")
    if set(by_id) != set(expected_ids):
        raise ValueError(f"Incomplete or mismatched analysis coverage; missing={sorted(set(expected_ids) - set(by_id))}, "
                         f"extra={sorted(set(by_id) - set(expected_ids))}.")
    for entry in manifest["auditions"]:
        candidate_id = entry["id"]
        if entry["filename"] != candidate_id + ".html" or Path(entry["filename"]).name != entry["filename"]:
            raise ValueError("Invalid presentation filename.")
        pair = by_id[candidate_id]
        html_bytes = (args.manifest.parent / entry["filename"]).read_bytes()
        html_hash = hashlib.sha256(html_bytes).hexdigest()
        if html_hash != pair["source_html_sha256"]:
            raise ValueError(f"Presentation bytes differ from the measured input: {candidate_id}.")
        match = re.search(r'<script id="data" type="application/json">(.*?)</script>', html_bytes.decode(), re.S)
        if match is None:
            raise ValueError(f"Missing measured presentation payload: {candidate_id}.")
        source_audit = json.loads(match[1])["audit"]
        for metric in ("shore", "sensitivity"):
            if pair["source_export_hashes"][metric] != source_audit[metric + "_export_sha256"]:
                raise ValueError(f"Mismatched native export provenance: {candidate_id}/{metric}.")
        if (pair["source_commit"] != manifest["source_commit"] or pair["source_commit"] != source_audit["source_commit"]
                or pair["fps"] != entry["audit"]["fps"] or pair["fps"] != source_audit["fps"]):
            raise ValueError(f"Mismatched native source or frame rate: {candidate_id}.")
    # Resolve every expected plot before writing summaries, so a partial capture
    # cannot leave apparently complete publication outputs behind.
    for route, _ in ROUTES:
        for view in ("overview", "detail"):
            pair = by_id[f"{route}-forward-{view}"]
            if any(pair[metric]["rgb_activity"]["normalized_cumulative_change"] is None
                   for metric in ("shore", "sensitivity")):
                raise ValueError(f"No rendered activity for {route}/{view}.")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    summaries = []
    for candidate_id, pair in sorted(by_id.items()):
        stem, direction, view = candidate_id.rsplit("-", 2)
        summary = {"id": candidate_id, "route": stem, "direction": direction, "view": view,
                   "source_html_sha256": pair["source_html_sha256"],
                   "paired_departure_pixels_equal": pair["paired_departure_pixels_equal"],
                   "paired_arrival_pixels_equal": pair["paired_arrival_pixels_equal"]}
        for metric in ("shore", "sensitivity"):
            stream = pair[metric]
            profile = stream["rgb_activity"]
            compact = {key: value for key, value in profile.items()
                       if key not in ("normalized_cumulative_change", "active_sample_times_seconds", "reference_septic_progress")}
            compact["endpoint_thresholds"] = stream["endpoint_thresholds"]
            compact["holds"] = stream["holds"]
            compact["robustness_absolute_area_error"] = {
                "half_resolution": stream["half_resolution_rgb_activity"]["absolute_area_error"],
                "half_rate": stream["half_rate_rgb_activity"]["absolute_area_error"],
                **{f"changed_pixels_above_{threshold}": value["absolute_area_error"]
                   for threshold, value in stream["changed_pixel_activity"].items()},
            }
            summary[metric] = compact
            endpoint = next(item for item in stream["endpoint_thresholds"]
                            if item["mean_absolute_rgb_threshold_255"] == 1)
            rows.append({
                "id": candidate_id, "route": stem, "direction": direction, "view": view,
                "metric": metric, "total_rgb_activity_255": profile["total_accumulated_change"],
                "absolute_area_error": profile["absolute_area_error"],
                "signed_area_bias": profile["signed_area_bias"],
                "maximum_front_loading": profile["maximum_front_loading"],
                "maximum_back_loading": profile["maximum_back_loading"],
                **{f"q{round(item['activity_fraction'] * 100):02d}_seconds": item["time_seconds"]
                   for item in profile["quantiles"]},
                "first_quarter_activity": profile["windows"][0]["activity_fraction"],
                "last_quarter_activity": profile["windows"][3]["activity_fraction"],
                "departure_at_1rgb_seconds": endpoint["sustained_departure_seconds"],
                "settle_at_1rgb_seconds": endpoint["sustained_settle_seconds"],
            })
        summaries.append(summary)
    summary_report = {
        "format": "fractalsync-metric-validation-summary", "version": 1,
        "analysis_sha256": hashlib.sha256(raw).hexdigest(),
        "presentation_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "analysis_script_sha256": report["analysis_script_sha256"],
        "interpretation": report["interpretation"], "normalization": report["normalization"],
        "results": summaries,
    }
    (args.output / "summary.json").write_text(json.dumps(summary_report, indent=2, allow_nan=False) + "\n")
    with (args.output / "timing.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    for view, description in (("overview", "Full set: center [0, 0], zoom 0.9"),
                              ("detail", "Upper detail: center [0, 0.65], zoom 2.5")):
        fig, axes = plt.subplots(2, 3, figsize=(14, 8.3), sharex=True, sharey=True)
        for ax, (route, title) in zip(axes.flat, ROUTES):
            pair = by_id[f"{route}-forward-{view}"]
            reference = pair["shore"]["rgb_activity"]
            times = reference["active_sample_times_seconds"]
            ax.plot(times, [100 * x for x in reference["reference_septic_progress"]],
                    color="#777777", linestyle="--", linewidth=1.6, label="Authored easing", zorder=1)
            for metric, label in (("shore", "Shore"), ("sensitivity", "Sensitivity")):
                profile = pair[metric]["rgb_activity"]
                if profile["normalized_cumulative_change"] is None:
                    raise ValueError(f"No rendered activity for {route}/{view}/{metric}.")
                ax.plot(times, [100 * x for x in profile["normalized_cumulative_change"]],
                        color=COLORS[metric], linewidth=2, label=label)
            shore_error = pair["shore"]["rgb_activity"]["absolute_area_error"]
            sensitivity_error = pair["sensitivity"]["rgb_activity"]["absolute_area_error"]
            ax.set_title(title, fontsize=12, loc="left", pad=11)
            ax.text(0.02, 0.94, f"Mean mismatch: {100 * shore_error:.2f} / {100 * sensitivity_error:.2f} pp",
                    transform=ax.transAxes, fontsize=10, va="top", color="#454545")
            ax.set_xlim(1, 9); ax.set_ylim(0, 105)
            ax.set_xticks([1, 3, 5, 7, 9]); ax.set_yticks([0, 25, 50, 75, 100])
            ax.grid(alpha=0.15)
        for ax in axes[:, 0]:
            ax.set_ylabel("Accumulated image change (%)")
        for ax in axes[-1]:
            ax.set_xlabel("Clip time (seconds)")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=3, loc="upper right", bbox_to_anchor=(0.97, 0.95), frameon=False)
        fig.suptitle("When the visible change happens", x=0.07, y=0.98, ha="left", fontsize=20, weight="bold")
        fig.text(0.07, 0.925, description + " · travel 1–9 seconds · forward directions", fontsize=11, color="#555555")
        fig.text(0.07, 0.025, "Mismatch is the mean absolute cumulative deviation from authored easing, in percentage points.\n"
                 "Raw RGB change before video compression; these timing diagnostics do not measure perceptual smoothness.",
                 fontsize=10, color="#555555", linespacing=1.6)
        fig.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.13, hspace=0.35, wspace=0.17)
        fig.savefig(args.output / f"FractalSync-metric-timing-{view}.png", dpi=160, facecolor="white")
        plt.close(fig)
    print(json.dumps({"pairs": len(summaries), "output": str(args.output.resolve())}))


if __name__ == "__main__":
    main()
