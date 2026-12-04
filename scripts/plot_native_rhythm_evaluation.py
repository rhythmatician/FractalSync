"""Plot the native rhythmic-source benchmark without running another estimator.

The summary and JSONL trace come from `native_rhythm_evaluation`. Counts are
cross-checked before plotting. Frequency estimates, truth, candidate evidence
and executed values are drawn as emitted by Rust; no selection or phase fit
is performed here. The PNG and SVG have deterministic metadata.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.ticker import PercentFormatter

INK = "#253342"
GRAY = "#6A7784"
BLUE = "#0072B2"
PURPLE = "#8B4E9F"
AMBER = "#E4B04B"
MISSING = "#DDE3E8"
RED = "#B8413C"
LIGHT = "#EBEFF2"
SELECTED = {"acquired", "tracking", "reacquired"}
CASE_LABELS = {
    "stationary_2hz_narrow": "Stationary 2 Hz",
    "dual_2_3hz_low": "Two rates: 2 Hz selector",
    "dual_2_3hz_high": "Two rates: 3 Hz selector",
    "dual_2_3hz_broad": "Two rates: broad selector",
    "interruption_2hz_narrow": "Four-second interruption",
    "tempo_step_2_to_2_7hz_broad": "2 → 2.7 Hz step",
    "smooth_chirp_2_to_3hz_broad": "2 → 3 Hz smooth ramp",
    "unmodulated_tone_narrow": "Unmodulated tone",
    "silence_narrow": "Silence",
}


def read_inputs(summary_path: Path, trace_path: Path) -> tuple[dict, dict]:
    summary = json.loads(summary_path.read_text())
    if summary["protocol"]["version"] not in {"native-rhythm-evaluation/1", "native-rhythm-evaluation/2"}:
        raise ValueError("unsupported native rhythmic-source report version")
    cases = {case["case_id"]: case for case in summary["cases"]}
    if cases.keys() != CASE_LABELS.keys():
        raise ValueError("the overview expects the complete nine-case synthetic suite")
    rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with trace_path.open() as stream:
        for line in stream:
            row = json.loads(line)
            case_id = row["case_id"]
            if row["kind"] != "tick" or case_id not in cases:
                raise ValueError("unexpected trace row")
            if row["source_id"] != cases[case_id]["source_id"]:
                raise ValueError("trace and summary source identities differ")
            if not all(math.isfinite(row[key]) for key in (
                "observation_time_seconds", "available_time_seconds", "executed_value"
            )):
                raise ValueError("nonfinite trace value")
            if row["available_time_seconds"] < row["observation_time_seconds"]:
                raise ValueError("evidence arrived before its observation")
            if rows[case_id]:
                previous = rows[case_id][-1]["observation"]
                current = row["observation"]
                if any(current[key] != previous[key] for key in ("sample_rate_hz", "stream_epoch")):
                    raise ValueError("observation clock changed within a case")
                if current["sample_index"] <= previous["sample_index"]:
                    raise ValueError("unordered observations")
            rows[case_id].append(row)
    for case_id, case in cases.items():
        whole = scoring_window(case, "whole")
        counts = Counter(row["selection"]["status"] for row in rows[case_id])
        if len(rows[case_id]) != case["canonical_tick_count"] or len(rows[case_id]) != whole["opportunities"]:
            raise ValueError(f"incomplete trace for {case_id}")
        if any(counts[status] != whole["status_counts"][status]
               for status in (*SELECTED, "missing", "ambiguous", "invalid")):
            raise ValueError(f"trace and summary outcome counts differ for {case_id}")
        if any(row["selection"]["status"] not in SELECTED | {"missing", "ambiguous", "invalid"}
               for row in rows[case_id]):
            raise ValueError("unknown selection status")
    return cases, rows


def scoring_window(case: dict, label: str) -> dict:
    return next(window for window in case["metrics"]["windows"] if window["window"]["label"] == label)


def selected_frequency(row: dict) -> float:
    selection = row["selection"]
    return selection["value"]["frequency_hz"] if selection["status"] in SELECTED else math.nan


def frequency_panel(ax: Axes, title: str, limits: tuple[float, float]) -> None:
    ax.set_title(title, loc="left", weight="semibold", fontsize=12, pad=12)
    ax.set_xlim(*limits)
    ax.set_ylim(1.55, 3.45)
    ax.set_yticks([1.5, 2, 2.5, 3, 3.5])
    ax.set_ylabel("Temporal frequency (Hz)")
    ax.set_xlabel("Observation time (s)")
    ax.grid(color=LIGHT, linewidth=.8)
    ax.set_axisbelow(True)
    ax.axvspan(6, 12, color=LIGHT, zorder=0)


def frequency_series(ax: Axes, rows: list[dict], *, color: str = BLUE, label: str = "Selected") -> None:
    ax.plot([row["observation_time_seconds"] for row in rows],
            [selected_frequency(row) for row in rows], color=color, linewidth=1.5, label=label)


def truth_series(ax: Axes, rows: list[dict]) -> None:
    ax.plot([row["observation_time_seconds"] for row in rows],
            [row["truth"][0]["frequency_hz"] if len(row["truth"]) == 1 else math.nan for row in rows],
            color=INK, linestyle="--", linewidth=1.4, label="Fixture truth")


def plot(summary_path: Path, trace_path: Path, destination: Path) -> None:
    cases, rows = read_inputs(summary_path, trace_path)
    protocol = json.loads(summary_path.read_text())["protocol"]
    recent = protocol.get("provider", {}).get("profile") == "recent"
    override_q = protocol.get("provider", {}).get("diagnostic_analysis_q")
    profile = "recent evidence" if recent else "controlled PCM baseline"
    if override_q is not None:
        profile = f"diagnostic memory q = {override_q:g}"
    settings = "q = 1 + three-cycle support" if recent else "default CycleBank 4"
    if override_q is not None:
        settings = f"diagnostic CycleBank q = {override_q:g}"
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#A0AAB4", "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "svg.hashsalt": "fractal-sync-native-rhythm-evaluation-v1",
    })
    fig = plt.figure(figsize=(15, 12.6))
    grid = fig.add_gridspec(3, 2, height_ratios=[1.15, 1, 1])
    fig.subplots_adjust(left=.165, right=.975, top=.86, bottom=.13, hspace=.58, wspace=.27)
    fig.text(.165, .965, f"Native rhythmic source: {profile}", fontsize=21, weight="semibold")
    fig.text(.165, .935, f"Canonical Rust pipeline · {settings} · 7 signals, 9 selectors · 36 seconds per signal",
             fontsize=11.5, color=GRAY)

    coverage = fig.add_subplot(grid[0, :])
    coverage.set_title("A   Selection coverage over the entire recording, including startup", loc="left",
                       fontsize=12.5, weight="semibold", pad=35)
    left = [0.0] * len(CASE_LABELS)
    for status, color, label in (("selected", BLUE, "Selected"), ("ambiguous", AMBER, "Ambiguous"),
                                  ("missing", MISSING, "Missing"), ("invalid", RED, "Invalid")):
        values = [scoring_window(cases[name], "whole")["status_counts"][status]
                  / scoring_window(cases[name], "whole")["opportunities"] for name in CASE_LABELS]
        coverage.barh(range(len(CASE_LABELS)), values, left=left, color=color, height=.68, label=label)
        if status == "selected":
            for position, value in enumerate(values):
                if value >= .1:
                    coverage.text(value / 2, position, f"{100 * value:.1f}%", ha="center", va="center",
                                  color="white", fontsize=9.5)
        left = [a + b for a, b in zip(left, values)]
    coverage.set_yticks(range(len(CASE_LABELS)), CASE_LABELS.values())
    coverage.invert_yaxis()
    coverage.set_xlim(0, 1)
    coverage.set_xticks([0, .25, .5, .75, 1])
    coverage.xaxis.set_major_formatter(PercentFormatter(1))
    opportunity_counts = {scoring_window(case, "whole")["opportunities"] for case in cases.values()}
    if len(opportunity_counts) != 1:
        raise ValueError("the overview expects equal observation counts")
    coverage.set_xlabel(f"Share of {opportunity_counts.pop():,} canonical observations per selector")
    coverage.legend(loc="lower left", bbox_to_anchor=(-.006, 1.015), ncol=4, frameon=False,
                    borderaxespad=0, handlelength=1.7)
    coverage.spines[["left", "bottom"]].set_visible(False)
    coverage.tick_params(axis="y", length=0)

    gap = fig.add_subplot(grid[1, 0])
    gap.set_title("B   Interruption and executed release" if recent else "B   Interruption: modulation persists through silence", loc="left",
                  fontsize=12, weight="semibold", pad=12)
    gap_rows = rows["interruption_2hz_narrow"]
    gap.plot([r["available_time_seconds"] for r in gap_rows], [r["executed_value"] for r in gap_rows],
             linewidth=1.25, color=BLUE, label="Executed source")
    gap.axvspan(16, 20, color=RED, alpha=.1, label="Exact zero PCM")
    gap.set_xlim(14, 22)
    gap.set_ylim(-.03, 1.3)
    gap.set_yticks([0, .25, .5, .75, 1])
    gap.set_xlabel("Reference delivery time (s)")
    gap.set_ylabel("Normalized scalar")
    gap.grid(axis="y", color=LIGHT)
    gap.legend(loc="upper left", frameon=False, fontsize=9.5, ncol=2)
    gap_metrics = scoring_window(cases["interruption_2hz_narrow"], "zero_pcm_gap")
    gap.text(.5, .81, f"{gap_metrics['status_counts']['selected']} / {gap_metrics['opportunities']} gap observations selected", ha="center", transform=gap.transAxes,
             fontsize=9.4, color=RED)

    step = fig.add_subplot(grid[1, 1])
    frequency_panel(step, "C   Rate step and qualified candidates" if recent else "C   Rate step: old and new candidates block selection", (12, 36))
    step_rows = rows["tempo_step_2_to_2_7hz_broad"]
    candidate_times = [r["observation_time_seconds"] for r in step_rows for _ in r["candidates"]]
    candidate_frequencies = [c["value"]["frequency_hz"] for r in step_rows for c in r["candidates"]]
    step.scatter(candidate_times, candidate_frequencies, s=1.6, color="#AAB4BC", alpha=.6,
                 linewidths=0, label="Observed candidates", rasterized=True)
    frequency_series(step, step_rows)
    truth_series(step, step_rows)
    step.axvline(18, color=GRAY, linewidth=.8)
    step.legend(loc="upper left", frameon=False, fontsize=9, ncol=2, columnspacing=1)
    step_metrics = scoring_window(cases["tempo_step_2_to_2_7hz_broad"], "after_step")
    step.text(.02, .09, f"{step_metrics['frequency_correct_selected']} / {step_metrics['opportunities']} post-step observations within 5%", transform=step.transAxes,
              fontsize=9.6, color=GRAY, bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9})

    chirp = fig.add_subplot(grid[2, 0])
    frequency_panel(chirp, "D   Smooth rate change" if recent else "D   Smooth rate change: high coverage, lagging estimate", (6, 36))
    chirp_rows = rows["smooth_chirp_2_to_3hz_broad"]
    frequency_series(chirp, chirp_rows)
    truth_series(chirp, chirp_rows)
    chirp.legend(loc="upper left", frameon=False, fontsize=9.5)
    chirp_metrics = scoring_window(cases["smooth_chirp_2_to_3hz_broad"], "changing_frequency")
    chirp.text(.02, .09, f"{chirp_metrics['frequency_correct_selected']} / {chirp_metrics['opportunities']} ramp observations within 5%\nMean selected frequency error: {chirp_metrics['frequency_error_hz']['mean_signed']:.3f} Hz",
               transform=chirp.transAxes, fontsize=9.5, color=GRAY)

    dual = fig.add_subplot(grid[2, 1])
    frequency_panel(dual, "E   Simultaneous rates: both narrow selectors settle", (6, 36))
    low_rows = rows["dual_2_3hz_low"]
    for component in range(2):
        dual.plot([r["observation_time_seconds"] for r in low_rows],
                  [r["truth"][component]["frequency_hz"] for r in low_rows], color=INK,
                  linestyle="--", linewidth=1.3, label="Fixture truth" if component == 0 else None)
    frequency_series(dual, low_rows, label="2 Hz selector")
    frequency_series(dual, rows["dual_2_3hz_high"], color=PURPLE, label="3 Hz selector")
    dual.legend(loc="upper left", frameon=False, fontsize=9.3, ncol=2)
    broad_metrics = scoring_window(cases["dual_2_3hz_broad"], "held_out")
    dual.text(.02, .09, f"Broad selector: {broad_metrics['status_counts']['ambiguous']:,} / {broad_metrics['opportunities']:,} held-out observations ambiguous", transform=dual.transAxes,
              fontsize=9.3, color=GRAY)

    notes = [
        "Selected means exactly one eligible published mode. Qualification is a fixed input-fit test, not perceptual rhythm validation." if recent else
        "Selected means exactly one eligible observed mode. It does not imply an accurate frequency or current acoustic support.",
        "Broken blue lines retain abstentions. Gray points in C show all observed candidates; clipping only limits the plot's vertical range.",
        "Shading in D/E marks the frozen [6,12) s phase-calibration prefix. No phase correction is applied to these frequency plots.",
        "Controlled modulation is not annotated beat or musical-performance truth. B uses the declared reference delivery schedule.",
    ]
    for i, note in enumerate(notes):
        fig.text(.165, .082 - i * .018, note, fontsize=9.1, color=GRAY)
    destination.parent.mkdir(parents=True, exist_ok=True)
    svg_path = destination.with_suffix(".svg")
    fig.savefig(svg_path, metadata={
        "Date": None, "Creator": "FractalSync native rhythm characterization",
    })
    # Matplotlib emits trailing blanks in multiline SVG path coordinates.
    svg_path.write_text("\n".join(line.rstrip() for line in svg_path.read_text().splitlines()) + "\n")
    fig.savefig(destination.with_suffix(".png"), dpi=145, metadata={
        "Software": "FractalSync native rhythm characterization",
    })
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("destination", type=Path, help="output path stem; writes .svg and .png")
    args = parser.parse_args()
    plot(args.summary, args.trace, args.destination)
