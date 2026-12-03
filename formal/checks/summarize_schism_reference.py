#!/usr/bin/env python3
"""Preserve the measured Schism reference increment and optional research plots."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_blob_sha(path: Path) -> str:
    content = path.read_bytes()
    return hashlib.sha1(f"blob {len(content)}\0".encode()+content).hexdigest()


def compact_clock_result(data: dict) -> dict:
    result = {key: value for key, value in data.items()
              if key not in ("evaluation_intervals", "competing_gate_replay")}
    result["competing_gate_replay"] = {
        name: {"config": row["summary"]["config"],
               "all_ticks": row["summary"]["windows"]["all"],
               "archive_verification": row["archive_verification"]}
        for name, row in data["competing_gate_replay"].items()}
    intervals = []
    for interval in data["evaluation_intervals"]:
        row = {key: value for key, value in interval.items() if key != "pools"}
        row["pools"] = {}
        for name, pool in interval["pools"].items():
            small = {key: value for key, value in pool.items() if key != "roles"}
            small["roles"] = {}
            for role, values in pool["roles"].items():
                entry = {key: value for key, value in values.items() if key != "phase_diagnostics"}
                for coverage in entry["coverage"].values():
                    coverage["reference_rate_sensitivity"].pop("interpretation", None)
                phase = values["phase_diagnostics"]
                entry["phase_diagnostics"] = {key: phase[key] for key in
                    ("usable_runs", "rejected_unwrap_runs", "sum_run_spans_seconds", "runs")}
                small["roles"][role] = entry
            row["pools"][name] = small
        intervals.append(row)
    result["evaluation_intervals"] = intervals
    return result


def plots(summary: dict, directory: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    intervals = summary["clock_diagnostics"]["evaluation_intervals"]
    labels = ["Opening\n28–40 s", "Final verse\n362–372 s", "Final verse\n374–384 s",
              "Outro\n387–393 s", "Heavy outro\n396–402.5 s"]
    rates = np.array([row["quarter_rate_hz"]*60 for row in intervals])
    uncertainty = rates*np.array([row["rate_uncertainty_fraction"] for row in intervals])
    pools = [row["pools"]["native_direct"] for row in intervals]
    eighth = [p["roles"]["eighth"]["coverage"]["0.05"] for p in pools]
    figure, axes = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True,
                                gridspec_kw={"height_ratios": [1, 1.3]})
    x = np.arange(len(labels))
    axes[0].errorbar(x, rates, yerr=uncertainty, fmt="o", color="#146c8e", capsize=5, lw=2)
    axes[0].axhline(108.500076854, color="#727b85", linestyle="--", lw=1.2,
                    label="MIDI tempo after intro: 108.5")
    axes[0].set_ylabel("Quarter rate (BPM)")
    axes[0].set_title("Reference rates and native eighth-clock availability", loc="left", fontweight="bold")
    axes[0].text(.01, .94, "Bars: declared ±1% sensitivity, not confidence intervals",
                 transform=axes[0].transAxes, va="top", fontsize=10)
    axes[0].legend(loc="lower right", frameon=False)
    axes[0].set_ylim(105, 117)
    heights = [v["fraction"]*100 for v in eighth]
    axes[1].bar(x, heights, color=["#146c8e"]*3+["#278b83", "#b75b38"], width=.55)
    for i, value in enumerate(eighth):
        text = f"{value['fraction']*100:.1f}%\nSame-ID run: {value['longest_same_identity_run_seconds']:.2f} s"
        axes[1].text(i, max(heights[i]+3, 27), text, ha="center", fontsize=10)
    axes[1].set_ylim(0, 123)
    axes[1].set_ylabel("Ticks with any mode within ±5%\nof reference eighth rate (%)")
    axes[1].set_xticks(x, labels)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#dce2e5", linewidth=.6)
        axis.set_axisbelow(True)
    figure.text(.09, .015, "Retrospective candidate availability; no causal selector, beat phase, or meter accuracy is implied.", fontsize=10)
    figure.tight_layout(rect=[0, .04, 1, 1])
    figure.savefig(directory/"schism-reference-rates-and-coverage.png", dpi=180)
    plt.close(figure)

    models = [row for row in summary["bridge_comparison"]["models"] if row["velocity_weighted"]]
    pickup = next(row for row in summary["onset_correspondence"]["results"]
                  if row["label"] == "bridge_exit" and row["part"] == "all")["candidates"][0]["audio_start"]
    figure, axis = plt.subplots(figsize=(10, 4.5))
    for i, model in enumerate(models):
        value = model["predicted_drum_pickup_seconds"]
        axis.plot(value, i, "o", ms=9, color="#146c8e" if model["repeat_count"] == 12 else "#7c8995")
        axis.text(value+.3, i+.12, f"{value:.2f} s", fontsize=11)
    axis.axvline(pickup, color="#b75b38", linestyle="--", lw=1.8,
                label=f"Separate transient match: {pickup:.2f} s")
    axis.set_yticks(range(len(models)), [f"{m['repeat_count']} repeats" for m in models])
    axis.invert_yaxis()
    axis.set_xlim(294, 324)
    axis.set_ylim(3.55, -.65)
    axis.set_xlabel("Predicted first drum pickup in recording (seconds)")
    axis.set_title("Bridge repetition candidates checked against drum re-entry", loc="left", fontweight="bold")
    axis.legend(loc="upper left", bbox_to_anchor=(0, -.20), frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="x", color="#dce2e5", linewidth=.6)
    figure.text(.12, .015, "Chroma alone slightly favors 11 repeats; this comparison uses a separate transient sequence. No calibrated model probabilities.", fontsize=9)
    figure.tight_layout(rect=[0, .08, 1, 1])
    figure.savefig(directory/"schism-bridge-candidates.png", dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis_directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--figures", type=Path)
    args = parser.parse_args()
    folder = args.analysis_directory
    names = {
        "symbolic_reference_summary": "schism-midi-summary.json",
        "score_audit": "score-audit.json",
        "bridge_comparison": "bridge-repeat-comparison.json",
        "onset_correspondence": "local-onset-correspondence.json",
        "rate_reference": "evaluation-reference.json",
        "clock_diagnostics": "reference-clock-diagnostics.json",
    }
    summary = {key: json.loads((folder/name).read_text()) for key, name in names.items()}
    summary["score_audit"] = {"repository_path": "formal/checks/schism-score-audit.json",
                              "sha256": sha256(folder/names["score_audit"])}
    summary["clock_diagnostics"] = compact_clock_result(summary["clock_diagnostics"])
    summary["bridge_comparison"]["models"] = [
        {key: value for key, value in row.items() if key != "local_basin_minima"}
        for row in summary["bridge_comparison"]["models"]]
    for row in summary["onset_correspondence"]["results"]:
        row["candidates"] = row["candidates"][:3]
    for row in summary["rate_reference"]["evaluation_intervals"]:
        peaks = row.pop("whole_window_peaks")
        row["whole_window_peak_bpm_range"] = [min(p["quarter_bpm"] for p in peaks),
                                              max(p["quarter_bpm"] for p in peaks)]
        row.pop("excluded_low_band_checks")
        for half in row["half_window_checks"]:
            half.pop("observations")
    alignment = json.loads((folder/"alignment-candidates.json").read_text())
    summary["alignment_sensitivity"] = {
        "source_audio_sha256": alignment["source_audio_sha256"],
        "frame_seconds": alignment["frame_seconds"],
        "variants": [{k: v for k, v in row.items() if k != "map_audio_seconds"} for row in alignment["variants"]],
        "windows": [{key: value for key, value in row.items()
                     if key not in ("variant_fits", "central_fit", "audio_start_candidates", "audio_end_candidates")}
                    for row in alignment["windows"]],
        "interpretation": "Competing candidate paths only. Their median is not an accepted alignment, particularly when it averages different repeat copies or endpoint policies.",
    }
    code_names = [
        "build_schism_midi_reference.py", "align_schism_reference.py",
        "check_schism_onset_correspondence.py", "verify_schism_bridge_repetitions.py",
        "build_schism_evaluation_reference.py", "evaluate_schism_reference_clocks.py",
        "summarize_schism_reference.py", "test_schism_midi_reference.py",
        "test_schism_alignment.py", "test_schism_reference_clocks.py",
        "persistent_common_clock.py", "competing_clock_models.py",
    ]
    summary.update({
        "schema": "schism-reference-research-summary/1",
        "research_base_commit": "f135f9fcd261122354e3e29031fb9e92916a5446",
        "environment": {"python": platform.python_version(), **{
            package: importlib.metadata.version(package) for package in ["numpy", "scipy", "mido"]}},
        "source_code": {name: {"sha256": sha256(Path(__file__).parent/name),
                               "git_blob_sha": git_blob_sha(Path(__file__).parent/name)} for name in code_names},
        "retained_result_files": {path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)}
                                  for path in sorted(folder.iterdir())
                                  if path.is_file() and path.suffix in (".json", ".npz") and path.name != args.output.name},
        "scope": "Offline source audit and reference-guided assessment of unchanged native/persistent/gated clock outputs; no model receives score labels, no production behavior changes, no complete beat/bar annotation or calibrated relationship-validity posterior.",
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    if args.figures:
        args.figures.mkdir(parents=True, exist_ok=True)
        plots(summary, args.figures)


if __name__ == "__main__":
    main()
