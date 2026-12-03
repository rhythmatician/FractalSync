#!/usr/bin/env python3
"""Plot preserved Rust results for #343; no estimator or DSP is reimplemented.

Run from any directory:
    python formal/checks/plot_cycle_clock_results.py

Requires NumPy and Matplotlib. Reads the result envelopes and their checksum-
verified gzip JSONL traces, then writes PNG and SVG into docs/research/cycle-clock.
All curves use saved samples. Connecting lines are display interpolation only.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import TypeAlias, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import numpy.typing as npt

Json: TypeAlias = Union[None, bool, int, float, str, list["Json"], dict[str, "Json"]]
Record: TypeAlias = dict[str, Json]
Array: TypeAlias = npt.NDArray[np.float64]

BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
INK = "#253342"
GRAY = "#637180"


def as_record(value: Json) -> Record:
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def as_array(value: Json) -> list[Json]:
    if not isinstance(value, list):
        raise ValueError("Expected a JSON array")
    return value


def as_text(value: Json) -> str:
    if not isinstance(value, str):
        raise ValueError("Expected a JSON string")
    return value


def as_number(value: Json) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError("Expected a JSON number")
    return float(value)


def as_index(value: Json) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError("Expected a JSON integer")
    return value


def exactly_one(records: list[Record], **criteria: Json) -> Record:
    found = [r for r in records if all(r.get(k) == v for k, v in criteria.items())]
    if len(found) != 1:
        raise ValueError(f"Expected one record for {criteria}; found {len(found)}")
    return found[0]


@dataclass(frozen=True)
class Results:
    records: list[Record]
    traces: list[Record]

    @classmethod
    def read(cls, path: Path) -> Results:
        envelope = as_record(json.loads(path.read_text()))
        trace_path = path.parent / as_text(envelope["trace_file"])
        actual = hashlib.sha256(trace_path.read_bytes()).hexdigest()
        if actual != as_text(envelope["trace_sha256"]):
            raise ValueError(f"Trace checksum mismatch: {trace_path}")
        with gzip.open(trace_path, "rt", encoding="utf-8") as stream:
            traces = [as_record(json.loads(line)) for line in stream]
        return cls([as_record(r) for r in as_array(envelope["records"])], traces)

    def clock_rows(self, fixture: str, method: str) -> Array:
        experiment = exactly_one(self.records, fixture=fixture)
        result = exactly_one([as_record(m) for m in as_array(experiment["methods"])], method=method)
        trace = self.traces[as_index(result["trace_record"])]
        if trace["fixture"] != fixture or trace["method"] != method:
            raise ValueError("Clock trace fixture/method mismatch")
        columns = as_array(trace["columns"])
        if columns != ["time", "true_hz", "estimated_hz", "unwrapped_phase_error", "supported"]:
            raise ValueError("Unexpected clock trace columns")
        output: list[list[float]] = []
        for value in as_array(trace["rows"]):
            row = as_array(value)
            if len(row) != 5 or not isinstance(row[4], bool):
                raise ValueError("Malformed clock trace row")
            output.append([as_number(v) for v in row[:4]] + [float(row[4])])
        return np.asarray(output, dtype=float)


def rejection_fraction(record: Record) -> Array:
    labels = as_array(record["gate_order"])
    accepted = labels.index("accepted")
    bins = [as_array(row) for row in as_array(record["gate_counts_by_true_phase_bin"])]
    total = np.asarray([sum(as_number(v) for v in row) for row in bins])
    passed = np.asarray([as_number(row[accepted]) for row in bins])
    if np.any(total == 0):
        raise ValueError("Empty phase bin")
    return (total - passed) / total


def draw(measurement: Results, joint: Results, output: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 12,
        "axes.labelsize": 13, "axes.titlesize": 15,
        "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#A0AAB4", "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "svg.fonttype": "none",
        "svg.hashsalt": "FractalSync-cycle-clock-v1",
    })
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 11.2))
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.16, top=0.84,
                        wspace=0.25, hspace=0.56)
    fig.suptitle("CycleBank phase distortion and waveform-aware clock trials",
                 x=0.075, y=0.965, ha="left", fontsize=20, fontweight="semibold")
    fig.text(0.075, 0.928, "Recorded Rust results · synthetic inputs · research estimators with declared priors",
             fontsize=13, color=GRAY)

    for ax in axes.flat:
        ax.grid(axis="y", color="#DEE3E8", linewidth=0.7)
        ax.set_axisbelow(True)

    ax = axes[0, 0]
    scale = exactly_one(measurement.records, kind="single_scale", waveform="offset_cosine",
                        causal_center=False, q_cycles=4.0, nominal_hz=1.953125, true_modulation_hz=0.0)
    rows = [as_record(row) for row in as_array(scale["last_24_hops"])]
    turns = np.asarray([as_number(r["true_phase"]) / math.tau for r in rows])
    order = np.argsort(turns)
    raw_sd = as_number(as_record(as_record(scale["raw_remodulated_phase"])["wrapped_phase_error_rad"])["sd"])
    corrected_sd = as_number(as_record(as_record(scale["canonical_corrected_phase"])["wrapped_phase_error_rad"])["sd"])
    for field, color, label in [
        ("raw_phase_error", BLUE, f"Before compensation (SD {raw_sd:.3g} rad)"),
        ("corrected_phase_error", ORANGE, f"Compensated (SD {corrected_sd:.3g} rad)"),
    ]:
        errors = np.asarray([as_number(r[field]) for r in rows])
        ax.plot(turns[order], errors[order], color=color, linewidth=2.4,
                marker="o", markersize=3.7, label=label)
    ax.set_title("A  Phase compensation amplifies steady ripple", loc="left", pad=31)
    ax.text(0, 1.025, "Offset cosine, 1.953125 Hz; q_cycles = 4", transform=ax.transAxes, color=GRAY)
    ax.set(xlim=(0, 1), ylim=(-0.18, 0.37), xlabel="True input phase (turns)", ylabel="Phase error (rad)")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.legend(loc="upper right", frameon=False, fontsize=12)

    ax = axes[0, 1]
    raw = exactly_one(measurement.records, kind="full_bank", causal_center=False,
                      true_drift_hz=0.0, phase_correction_gain=0.65)
    centered = exactly_one(measurement.records, kind="full_bank", causal_center=True,
                           true_drift_hz=0.0, phase_correction_gain=0.65)
    x = (np.arange(16) + 0.5) / 16
    ax.bar(x, rejection_fraction(raw), width=0.92/16, color=ORANGE, alpha=0.8,
           label="Raw evidence", zorder=2)
    ax.plot(x, rejection_fraction(centered), "o-", color=GREEN, linewidth=2,
            markersize=4, label="Causal mean removed", zorder=3)
    ax.set_title("B  Rejections repeat at the same cycle positions", loc="left", pad=31)
    ax.text(0, 1.025, "Steady 3:4 pair; all raw rejections are at the phase-variance gate",
            transform=ax.transAxes, color=GRAY, fontsize=12)
    ax.set(xlim=(0, 1), ylim=(-0.055, 1.17), xlabel="True common-cycle phase (turns)",
           ylabel="Rejected nominations within bin")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="upper center", ncol=2, frameon=False, columnspacing=1.0,
              handlelength=1.6, bbox_to_anchor=(0.5, 1.03))

    methods = [
        ("profile_chirp_k4", BLUE, "Waveform profile + linear rate drift"),
        ("integrated_bank_rate", ORANGE, "Integrated CycleBank rate"),
        ("smoothed_bank_rate", GREEN, "Smoothed CycleBank rate"),
    ]
    ax = axes[1, 0]
    truth = joint.clock_rows("tempo_drift", "profile_chirp_k4")
    ax.plot(truth[:, 0], truth[:, 1], color=INK, linestyle="--", linewidth=2.1,
            label="True common-cycle frequency", zorder=3)
    for method, color, label in methods:
        a = joint.clock_rows("tempo_drift", method)
        ax.plot(a[:, 0], a[:, 2], color=color, linewidth=2, label=label)
        unsupported = a[:, 4] == 0
        ax.scatter(a[unsupported, 0], a[unsupported, 2], marker="x", color=color,
                   s=35, linewidths=1.5, zorder=4)
    ax.set_title("C  Tracking a genuine rate change", loc="left", pad=31)
    ax.text(0, 1.025, "The harmonic profile follows this slow drift more closely",
            transform=ax.transAxes, color=GRAY)
    ax.set(xlim=(12, 52), xlabel="Time (s)", ylabel="Common-cycle frequency (Hz)")
    ax.set_xticks([12, 20, 28, 36, 44, 52])

    ax = axes[1, 1]
    ax.axhline(0, color=INK, linestyle="--", linewidth=1.4)
    ax.axvline(26, color=GRAY, linestyle=":", linewidth=1.4)
    for method, color, _ in methods:
        a = joint.clock_rows("waveform_change", method)
        take = (a[:, 0] >= 24) & (a[:, 0] <= 32)
        ax.plot(a[take, 0], 1000 * (a[take, 2] - a[take, 1]), color=color, linewidth=2)
    ax.set_title("D  Waveform change produces a false rate excursion", loc="left", pad=31)
    ax.text(0, 1.025, "Waveform changes at 26 s; true rate remains 0.64 Hz",
            transform=ax.transAxes, color=GRAY)
    ax.set(xlim=(24, 32), xlabel="Time (s)", ylabel="Frequency error (mHz)")
    ax.set_xticks([24, 26, 28, 30, 32])

    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.52, 0.062), columnspacing=2.0, handlelength=3.2)
    fig.text(0.075, 0.035,
             "A: one recorded cycle. B: 1,875 ticks after warmup. C–D: saved traces every 8 hops (0.171 s).",
             fontsize=12, color=GRAY)
    fig.text(0.075, 0.012,
             "× marks unsupported estimates. Lines connect saved samples; they do not add intermediate measurements.",
             fontsize=12, color=GRAY)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, metadata={"Software":"FractalSync preserved-result plot"})
    fig.savefig(output.with_suffix(".svg"), metadata={"Date":None, "Creator":"FractalSync preserved-result plot"})
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=root / "docs/research/cycle-clock/cycle-clock-diagnostics.png")
    args = parser.parse_args()
    checks = root / "formal/checks"
    draw(Results.read(checks / "cycle-measurement-probe-results.json"),
         Results.read(checks / "joint-cycle-clock-results.json"), args.output)
    print(args.output)


if __name__ == "__main__":
    main()
