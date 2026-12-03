"""Plot preserved full-recording CycleBank comparisons, without reading audio.

    python scripts/plot_cycle_clock_music.py

Only stored statistics and Rust-emitted forecasts are drawn. Both compressed
companion hashes are verified before plotting. SVG identifiers and image
metadata are fixed so the same data/toolchain produce identical figures.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.ticker import PercentFormatter
import numpy as np

from compare_cycle_clock_music import Json, array, mapping, number, read_json, rows

INK = "#253342"
GRAY = "#687583"
BLUE = "#0072B2"
ORANGE = "#D55E00"
LIGHT = "#E6EBEF"


def companion(report: dict[str, Json], name: str, directory: Path) -> dict[str, Json]:
    artifact = mapping(mapping(report["artifacts"])[name])
    path = directory / str(artifact["path"])
    compressed = path.read_bytes()
    if hashlib.sha256(compressed).hexdigest() != artifact["sha256"]:
        raise ValueError(f"{name} companion compressed checksum mismatch")
    content = gzip.decompress(compressed)
    if hashlib.sha256(content).hexdigest() != artifact["uncompressed_sha256"]:
        raise ValueError(f"{name} companion uncompressed checksum mismatch")
    return mapping(json.loads(content))


def format_axis(ax: Axes, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=14, fontweight="semibold", pad=16)
    ax.grid(axis="y", color=LIGHT, linewidth=.8)
    ax.set_axisbelow(True)


def plot(report_path: Path, destination: Path) -> None:
    report = read_json(report_path)
    baseline = companion(report, "baseline", report_path.parent)
    candidate = companion(report, "candidate", report_path.parent)
    windows = [mapping(w) for w in array(report["paired_windows_100ms"])]
    old = {int(number(r["event_sample"])): r for r in rows(baseline)
           if r["horizon_ms"] == 100 and r["status"] == "predicted"}
    new = {int(number(r["event_sample"])): r for r in rows(candidate)
           if r["horizon_ms"] == 100 and r["status"] == "predicted"}
    common = sorted(old.keys() & new.keys())
    if len(common) != sum(int(number(w["common_predictions"])) for w in windows):
        raise ValueError("passage summaries and raw paired forecasts disagree")
    if any(old[k]["origin_sample"] != new[k]["origin_sample"] for k in common):
        raise ValueError("paired forecasts do not use identical origins")

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.labelsize": 11.2, "xtick.labelsize": 10.7, "ytick.labelsize": 10.7,
        "legend.fontsize": 10.2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#A0AAB4", "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "svg.hashsalt": "fractal-sync-cycle-clock-schism-v1",
    })
    fig = plt.figure(figsize=(14.6, 9.2))
    grid = fig.add_gridspec(2, 5, height_ratios=[1.05, 1.0])
    ax_passages = fig.add_subplot(grid[0, :])
    ax_coverage = fig.add_subplot(grid[1, :2])
    ax_events = fig.add_subplot(grid[1, 2:])
    fig.subplots_adjust(left=.075, right=.978, top=.83, bottom=.155, hspace=.58, wspace=.65)

    duration = number(mapping(report["input"])["source_duration_seconds"])
    fig.text(.075, .966, "CycleBank on the supplied Schism recording", fontsize=21, weight="semibold")
    fig.text(.075, .928,
             f"{duration:.1f} seconds of audio · default settings · 15 seconds of calibration in each 60-second window",
             fontsize=11.8, color=GRAY)

    format_axis(ax_passages, "A   100 ms forecasts: passage error in cycles")
    x = np.arange(len(windows), dtype=float)
    width = .23
    series = [
        ("baseline_cycle_error", GRAY, "CycleBank 2", -width),
        ("candidate_cycle_error", BLUE, "CycleBank 3", 0.0),
        ("candidate_half_turn_control_cycle_error", ORANGE, "3, half-turn reference control", width),
    ]
    for field, color, label, offset in series:
        values = [number(mapping(w[field])["rmse_cycles"]) if number(w["common_predictions"]) else np.nan
                  for w in windows]
        bars = ax_passages.bar(x + offset, values, width * .92, color=color, label=label)
        for bar, window in zip(bars, windows):
            if number(window["common_predictions"]) <= 1:
                bar.set_alpha(.35)
                bar.set_hatch("///")
                bar.set_edgecolor(color)
    labels = [f"{number(w['start_seconds']):.0f}–{number(w['end_seconds']):.0f} s\nn = {int(number(w['common_predictions']))}"
              for w in windows]
    ax_passages.set_xticks(x, labels)
    ax_passages.set_ylabel("RMS timing error / current period")
    ax_passages.set_ylim(0, .72)
    ax_passages.set_yticks([0, .2, .4, .6])
    ax_passages.legend(loc="upper left", bbox_to_anchor=(.001, 1.02), ncol=3, frameon=False)
    ax_passages.text(.998, .98, "Lower is better", ha="right", va="top",
                     transform=ax_passages.transAxes, color=GRAY, fontsize=10)
    for i, window in enumerate(windows):
        if number(window["common_predictions"]) <= 1:
            ax_passages.text(i, .615, "1 pair only\nno passage conclusion", ha="center",
                             fontsize=9.4, color=ORANGE)

    format_axis(ax_coverage, "B   Forecast coverage")
    horizon_rows = {
        name: [mapping(h) for h in array(mapping(report[name])["onset_prediction"])]
        for name in ("baseline", "candidate")
    }
    positions = np.arange(len(horizon_rows["baseline"]))
    for name, color, label in (("baseline", GRAY, "CycleBank 2"), ("candidate", BLUE, "CycleBank 3")):
        coverage = [number(h["coverage"]) for h in horizon_rows[name]]
        ax_coverage.plot(positions, coverage, color=color, marker="o", markersize=5.5,
                         linewidth=2, label=label)
    ax_coverage.set_xticks(positions, [str(int(number(h["horizon_ms"]))) for h in horizon_rows["baseline"]])
    ax_coverage.set_ylim(0, 1.08)
    ax_coverage.set_yticks([0, .25, .5, .75, 1.0])
    ax_coverage.yaxis.set_major_formatter(PercentFormatter(1))
    ax_coverage.set_xlabel("Requested forecast horizon (ms)")
    opportunities = int(number(horizon_rows["candidate"][0]["opportunities"]))
    ax_coverage.set_ylabel(f"Predictions / {opportunities:,} opportunities")
    ax_coverage.legend(loc="lower left", frameon=False)
    longest = horizon_rows["candidate"][-1]
    ambiguous = int(number(mapping(longest["status_counts"]).get("cycle_ambiguous", 0)))
    ax_coverage.annotate(f"{ambiguous} cycle-ambiguous\nat 500 ms", xy=(positions[-1], number(longest["coverage"])),
                         xytext=(positions[-1] - 1.6, .38), fontsize=10, color=ORANGE,
                         arrowprops={"arrowstyle": "-", "color": ORANGE, "lw": 1})

    format_axis(ax_events, "C   Absolute errors retain long tails")
    times = [number(old[k]["event_time"]) for k in common]
    for forecasts, color, label, size in ((old, GRAY, "CycleBank 2", 11), (new, BLUE, "CycleBank 3", 10)):
        errors = [1000 * abs(number(forecasts[k]["error_seconds"])) for k in common]
        ax_events.scatter(times, errors, color=color, s=size, alpha=.44, linewidths=0, label=label)
    for window in windows:
        ax_events.axvspan(number(window["start_seconds"]), number(window["evaluation_start_seconds"]),
                          color=LIGHT, alpha=.42, zorder=0)
        if number(window["common_predictions"]) <= 1:
            continue
        passage_times = [number(old[k]["event_time"]) for k in common if old[k]["window"] == window["window"]]
        for name, color in (("baseline", GRAY), ("candidate", BLUE)):
            median = 1000 * number(mapping(window[name])["median_absolute_seconds"])
            ax_events.hlines(median, min(passage_times), max(passage_times),
                             colors=color, linewidth=2.2, zorder=4)
    ax_events.set_xlim(0, duration)
    ax_events.set_xticks([0, 60, 120, 180, 240, 300, 360, 405])
    ax_events.set_ylim(0, 1800)
    ax_events.set_yticks([0, 400, 800, 1200, 1600])
    ax_events.set_xlabel("Time in recording (s)")
    ax_events.set_ylabel("Absolute prediction error (ms)")
    ax_events.legend(loc="upper right", frameon=False)
    ax_events.text(.02, .97, f"{len(common)} shared events at 100 ms\nSegments: matched-event medians", transform=ax_events.transAxes,
                   va="top", fontsize=9.6, color=GRAY,
                   bbox={"facecolor": "white", "edgecolor": "none", "alpha": .8, "pad": 2})

    notes = [
        "Targets are canonical onset-envelope peaks, not annotated beats. The two versions can select different frequency levels.",
        "Calibration uses only each window's prefix (shaded in C). Cycle errors use the current origin period, also for the phase-shifted control.",
        "n counts common event/origin pairs. The ending remains inaccurate; the 240–300 s comparison contains only one paired forecast.",
    ]
    for i, note in enumerate(notes):
        fig.text(.075, .091 - i * .023, note, fontsize=9.5, color=GRAY)
    destination.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        metadata = {"Software": "FractalSync cycle-clock music diagnostic"} if extension == "png" else {
            "Creator": "FractalSync cycle-clock music diagnostic", "Date": None,
            "Title": "CycleBank on the supplied Schism recording",
        }
        path = destination.with_suffix("." + extension)
        fig.savefig(path, dpi=180, metadata=metadata)
        print(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("formal/checks/cycle-clock-music-schism.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/research/cycle-clock/cycle-clock-schism"))
    args = parser.parse_args()
    plot(args.input, args.output)


if __name__ == "__main__":
    main()
