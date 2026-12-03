#!/usr/bin/env python3
"""Plot preserved Rust clock-robustness results for #343.

    python formal/checks/plot_clock_robustness_results.py

Only plots recorded observations and reported error summaries; there is no
estimator or waveform generator here. The companion trace digest is verified.
Panels A-C keep the seed fixed between waveform models. Panel D explicitly
separates seed acquisition from the choice of waveform model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import numpy as np

from plot_cycle_clock_results import (
    Array,
    Record,
    Results,
    as_array,
    as_index,
    as_number,
    as_record,
    exactly_one,
)

BLUE = "#0072B2"
ORANGE = "#D55E00"
INK = "#253342"
GRAY = "#687583"


def method_record(results: Results, fixture: str, method: str) -> Record:
    experiment = exactly_one(results.records, fixture=fixture)
    return exactly_one([as_record(m) for m in as_array(experiment["methods"])], method=method)


def clock_rows(results: Results, fixture: str, method: str) -> Array:
    result = method_record(results, fixture, method)
    trace = results.traces[as_index(result["trace_record"])]
    if trace["fixture"] != fixture or trace["method"] != method:
        raise ValueError("Clock trace fixture/method mismatch")
    if as_array(trace["columns"]) != [
        "time", "generating_hz", "estimated_hz", "unwrapped_phase_error", "supported"
    ]:
        raise ValueError("Unexpected robustness trace columns")
    output: list[list[float]] = []
    for value in as_array(trace["rows"]):
        row = as_array(value)
        if len(row) != 5 or not isinstance(row[4], bool):
            raise ValueError("Malformed robustness trace row")
        output.append([as_number(v) for v in row[:4]] + [float(row[4])])
    if not output:
        raise ValueError(f"No trace for {fixture}/{method}")
    return np.asarray(output, dtype=float)


def draw_estimate(ax: Axes, rows: Array, color: str, label: str, *, error: bool = False) -> None:
    values = 1000 * (rows[:, 2] - rows[:, 1]) if error else rows[:, 2]
    supported = rows[:, 4] == 1
    if not np.any(supported):
        ax.plot(rows[:, 0], values, color=color, label=label,
                linestyle="--", linewidth=1.5, marker="x", markersize=4.8,
                markevery=8, zorder=3)
        return
    ax.plot(rows[:, 0], np.where(supported, values, np.nan), color=color,
            linewidth=2.1, label=label)
    # Unsupported diagnostic continuation is never shown as a valid estimate.
    if np.any(~supported):
        ax.plot(rows[:, 0], np.where(~supported, values, np.nan), color=color,
                linestyle="--", linewidth=1.5, marker="x", markersize=4.8,
                markevery=8, zorder=3)


def event_rmse(results: Results, fixture: str, method: str) -> float:
    record = method_record(results, fixture, method)
    # The Rust harness emits four named windows. Index 1 is [event,event+4s).
    experiment = exactly_one(results.records, fixture=fixture)
    if as_array(experiment["event_windows"])[1] != "event to +4s":
        raise ValueError("Unexpected event-summary windows")
    return 1000 * as_number(as_record(as_array(record["event_frequency"])[1])["rmse"])


def paired_target_rmse(results: Results, fixture: str, first: str, second: str) -> tuple[float, float, int]:
    experiment = exactly_one(results.records, fixture=fixture)
    pair = exactly_one([as_record(p) for p in as_array(experiment["paired_target_forecasts"])],
                       a=first, b=second)
    a, b = as_record(pair["a_error"]), as_record(pair["b_error"])
    n = as_index(a["count"])
    if n != as_index(b["count"]) or n == 0:
        raise ValueError("Invalid matched forecast comparison")
    return as_number(a["rmse"]), as_number(b["rmse"]), n


def format_panel(ax: Axes, title: str, subtitle: str) -> None:
    ax.set_title(title, loc="left", pad=33, fontweight="semibold")
    ax.text(0, 1.035, subtitle, transform=ax.transAxes, color=GRAY, fontsize=11.4)
    ax.set_xlabel("Time (s)")
    ax.grid(axis="y", color="#DDE3E9", linewidth=0.7)
    ax.set_axisbelow(True)


def draw(results: Results, output: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 12,
        "axes.labelsize": 12.3, "axes.titlesize": 14.6,
        "xtick.labelsize": 11.3, "ytick.labelsize": 11.3,
        "legend.fontsize": 10.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#A0AAB4", "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "svg.fonttype": "none",
        "svg.hashsalt": "FractalSync-clock-robustness-v1",
    })
    fig, axes = plt.subplots(2, 2, figsize=(14.7, 11.8))
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.205, top=0.835,
                        wspace=0.25, hspace=0.78)
    fig.suptitle("Clock robustness: changing waveform and finding the initial rate",
                 x=0.075, y=0.962, ha="left", fontsize=20, fontweight="semibold")
    fig.text(0.075, 0.927,
             "Recorded Rust experiments · supplied 3:4 channel roles · same-seed model comparisons in A–C",
             fontsize=12.5, color=GRAY)

    ax = axes[0, 0]
    fixture = "waveform_change"
    record = exactly_one(results.records, fixture=fixture)
    event = as_number(record["event_time"])
    for method, color, label in [
        ("global_bank_seed", BLUE, "Global waveform"),
        ("shape_bank_seed", ORANGE, "Blockwise waveform"),
    ]:
        draw_estimate(ax, clock_rows(results, fixture, method), color, label, error=True)
    ax.axhline(0, color=INK, linewidth=1, linestyle=":")
    ax.axvline(event, color=GRAY, linewidth=1.2, linestyle=":")
    format_panel(ax, "A  Waveform change at a fixed tempo",
                 f"Same CycleBank seed; shape changes at {event:g} s, rate stays 0.64 Hz")
    ax.set(xlim=(event - 2, event + 6), ylabel="Frequency error (mHz)", ylim=(-10, 21))
    ax.set_xticks(np.arange(event - 2, event + 7, 2))
    ax.legend(loc="upper right", frameon=False)
    a = event_rmse(results, fixture, "global_bank_seed")
    b = event_rmse(results, fixture, "shape_bank_seed")
    ax.text(0, -0.28, f"Next 4 s, rate RMSE: {a:.2f} → {b:.2f} mHz (global → blockwise).",
            transform=ax.transAxes, fontsize=11.4, color=GRAY)

    ax = axes[0, 1]
    fixture = "tempo_drift"
    reference = clock_rows(results, fixture, "global_bank_seed")
    ax.plot(reference[:, 0], reference[:, 1], color=INK, linewidth=2.5,
            linestyle=(0, (4, 3)), label="Generating rate", zorder=1)
    # Offset marker patterns keep nearly coincident measured traces visible.
    for method, color, label, marker, start in [
        ("global_bank_seed", BLUE, "Global waveform", "o", 0),
        ("shape_bank_seed", ORANGE, "Blockwise waveform", "s", 7),
    ]:
        rows = clock_rows(results, fixture, method)
        draw_estimate(ax, rows, color, label)
        ax.plot(rows[:, 0], np.where(rows[:, 4] == 1, rows[:, 2], np.nan),
                linestyle="none", marker=marker, fillstyle="none", color=color,
                markersize=4.5, markevery=(start, 16), zorder=4)
    format_panel(ax, "B  Genuine tempo drift remains visible",
                 "Same CycleBank seed; both models estimate rate and rate slope")
    ax.set(xlim=(12, 52), ylim=(0.545, 0.742), ylabel="Common-cycle frequency (Hz)")
    ax.set_xticks([12, 20, 28, 36, 44, 52])
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9,
              edgecolor="none")
    a = as_number(as_record(method_record(results, fixture, "global_bank_seed")["frequency_error_hz"])["rmse"])
    b = as_number(as_record(method_record(results, fixture, "shape_bank_seed")["frequency_error_hz"])["rmse"])
    ax.text(0, -0.28, f"Full scoring interval, rate RMSE: {1000*a:.2f} and {1000*b:.2f} mHz.",
            transform=ax.transAxes, fontsize=11.4, color=GRAY)

    ax = axes[1, 0]
    fixture = "waveform_change_with_drift"
    record = exactly_one(results.records, fixture=fixture)
    event = as_number(record["event_time"])
    for method, color, label in [
        ("global_validated_seed", BLUE, "Global waveform"),
        ("shape_validated_seed", ORANGE, "Blockwise waveform"),
    ]:
        draw_estimate(ax, clock_rows(results, fixture, method), color, label, error=True)
    ax.axhline(0, color=INK, linewidth=1, linestyle=":")
    ax.axvline(event, color=GRAY, linewidth=1.2, linestyle=":")
    format_panel(ax, "C  Waveform change during genuine drift",
                 f"Same validated seed; higher-harmonic shape changes at {event:.3f} s")
    ax.set(xlim=(event - 2, event + 7), ylim=(-10, 16), ylabel="Frequency error (mHz)")
    ax.set_xticks([22, 24, 26, 28, 30])
    ax.legend(loc="upper right", frameon=False)
    a = event_rmse(results, fixture, "global_validated_seed")
    b = event_rmse(results, fixture, "shape_validated_seed")
    x, y, n = paired_target_rmse(results, fixture, "global_validated_seed", "shape_validated_seed")
    ax.text(0, -0.28, f"Next 4 s, rate RMSE: {a:.2f} → {b:.2f} mHz.",
            transform=ax.transAxes, fontsize=11.4, color=GRAY)
    ax.text(0, -0.39, f"Matched target RMSE: {x:.4f} → {y:.4f} ({n:,} origins across the record).",
            transform=ax.transAxes, fontsize=11.1, color=GRAY)

    ax = axes[1, 1]
    fixture = "rectangular_pulses"
    record = exactly_one(results.records, fixture=fixture)
    original = as_number(as_record(record["bank_seed"])["hz"])
    validated = as_number(as_record(record["validated_seed"])["hz"])
    reference = clock_rows(results, fixture, "global_validated_seed")
    ax.plot(reference[:, 0], reference[:, 1], color=INK, linewidth=1.6,
            linestyle=":", label="Generating rate: 0.64 Hz", zorder=3)
    for method, color, label in [
        ("global_bank_seed", GRAY, f"Global, bank seed {original:.3f} Hz"),
        ("global_validated_seed", BLUE, f"Global, validated seed {validated:.3f} Hz"),
        ("shape_validated_seed", ORANGE, "Blockwise, same validated seed"),
    ]:
        draw_estimate(ax, clock_rows(results, fixture, method), color, label)
    format_panel(ax, "D  Acquisition escapes the wrong pulse-train seed",
                 "Both waveform models shown after acquisition; 18% duty cycle")
    ax.set(xlim=(12, 22), ylim=(0.45, 0.695), ylabel="Common-cycle frequency (Hz)")
    ax.set_xticks([12, 14, 16, 18, 20, 22])
    ax.legend(loc="center right", frameon=False, fontsize=10.6)
    ax.text(12.2, original - 0.015, "Unsupported continuation", color=GRAY, fontsize=10.5)
    x, y, n = paired_target_rmse(results, fixture, "global_validated_seed", "shape_validated_seed")
    ax.text(0, -0.28, f"Validated-seed target RMSE: {x:.4f} → {y:.4f} ({n:,} matched origins).",
            transform=ax.transAxes, fontsize=11.1, color=GRAY)
    ax.text(0, -0.39, "Acquisition restores support; the blockwise model is worse here.",
            transform=ax.transAxes, fontsize=11.1, color=GRAY)

    reference = clock_rows(results, "waveform_change", "global_bank_seed")
    cadence = float(np.median(np.diff(reference[:, 0])))
    blocks = as_index(exactly_one(results.records, fixture="waveform_change")["shape_blocks"])
    fig.text(0.075, 0.085,
             f"Blockwise model: fundamental quadratures span the full window; DC and harmonics 2–4 are fitted in {blocks} time blocks.",
             fontsize=11.7, color=GRAY)
    fig.text(0.075, 0.057,
             f"Saved traces every 8 hops ({cadence:.3f} s). Lines connect saved observations; dashed estimates with × are unsupported.",
             fontsize=11.7, color=GRAY)
    fig.text(0.075, 0.029,
             "Rate errors and 256 ms target-amplitude forecast errors measure different outcomes. A smaller rate error need not improve forecasts.",
             fontsize=11.7, color=GRAY)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, metadata={"Software": "FractalSync preserved-result plot"})
    fig.savefig(output.with_suffix(".svg"), metadata={"Date": None, "Creator": "FractalSync preserved-result plot"})
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path,
                        default=root / "formal/checks/cycle-clock-robustness-results.json")
    parser.add_argument("--output", type=Path,
                        default=root / "docs/research/cycle-clock/clock-robustness.png")
    args = parser.parse_args()
    draw(Results.read(args.results), args.output)
    print(args.output)


if __name__ == "__main__":
    main()
