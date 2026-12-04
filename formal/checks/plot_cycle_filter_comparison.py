"""Generate exact diagnostic figures from the #109 comparison and its designs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from compare_cycle_filter_bank import LABELS, db, designs


COLORS = {"fir": "#232d3b", "q4": "#999999", "matched_bandwidth": "#0072B2",
          "matched_delay": "#8b56a1", "elliptic": "#D55E00"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="PNG path; sibling SVG is also saved")
    args = parser.parse_args()
    report = json.loads(args.results.read_text())
    bank = designs(48000, 1000, 100)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold",
                         "svg.hashsalt": "fractalsync-109-filter-comparison"})
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.2))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.09, top=0.81, hspace=0.42, wspace=0.3)
    fig.suptitle("Native-rate analytic filtering: selectivity, delay and cost", x=0.08, y=0.985,
                 ha="left", fontsize=20, fontweight="bold")
    fig.text(0.08, 0.944, "48 kHz PCM · 1 kHz carrier · nominal ±100 Hz passband · 800 Hz output", fontsize=12)
    for design in bank:
        color = COLORS[design.name]
        style = ":" if design.name == "q4" else "-"
        f = np.geomspace(2, 1500, 1600)
        axes[0, 0].semilogx(f, db(np.abs(design.response(f))), color=color, linestyle=style,
                           lw=1.8, label=LABELS[design.name])
        fpass = np.linspace(0, 100, 1025)
        axes[0, 1].plot(fpass, 1000*design.delay_seconds(fpass), color=color, linestyle=style, lw=1.8)
        count = 9600
        if design.h is not None:
            step = np.concatenate((np.cumsum(design.h), np.full(count-len(design.h), np.sum(design.h))))
        else:
            step = np.real(design.lowpass(np.ones(count, dtype=complex)))
        axes[1, 0].plot(np.arange(count)/48, step/design.at(0).real, color=color, linestyle=style, lw=1.8)
    axes[0, 0].axvline(100, color="#bbbbbb", lw=1)
    axes[0, 0].axvline(150, color="#bbbbbb", lw=1)
    axes[0, 0].axhline(-65, color="#999999", lw=1, ls="--")
    axes[0, 0].set(xlim=(2, 1500), ylim=(-115, 3), xlabel="Baseband detuning (Hz)",
                   ylabel="Gain (dB)", title="A  Rejection across the transition and alias bands")
    axes[0, 0].text(170, -60, "−65 dB diagnostic gate", fontsize=9, color="#666666")
    axes[0, 1].set(xlim=(0, 100), ylim=(-1, 55), xlabel="Baseband detuning (Hz)",
                   ylabel="Group delay (ms)", title="B  Delay varies with frequency for IIR filters")
    axes[1, 0].axhline(1, color="#aaaaaa", lw=1, ls="--")
    axes[1, 0].set(xlim=(0, 180), ylim=(-0.15, 1.28), xlabel="Time since input step (ms)",
                   ylabel="Normalized response", title="C  Lower center delay can bring more ringing")
    benchmark = next(b for b in report["native"]["benchmarks"] if b["fs"] == 48000 and b["fc"] == 1000)
    kernels = [("cached_iir_lowpass", "Two-pole", COLORS["matched_bandwidth"]),
               ("experimental_sos_lowpass", "Elliptic SOS", COLORS["elliptic"]),
               ("symmetric_output_only_fir_lowpass", "Symmetric FIR", COLORS["fir"]),
               ("output_only_fir_lowpass", "Direct FIR", "#637386")]
    for index, (key, label, color) in enumerate(kernels):
        values = benchmark[key]
        median = values["median_ns_per_input_sample"]
        axes[1, 1].barh(index, median, color=color, height=0.62)
        axes[1, 1].scatter(values["sorted_ns_per_input_sample"], np.full(7, index),
                           s=8, color="#eeeeee", edgecolors="#333333", linewidths=0.4, zorder=3)
        axes[1, 1].text(median+2, index-0.14, f"{median:.1f}", va="bottom", fontsize=10)
    axes[1, 1].set_yticks(range(4), [k[1] for k in kernels], fontsize=9)
    axes[1, 1].invert_yaxis()
    cost_limit = max(max(benchmark[k[0]]["sorted_ns_per_input_sample"]) for k in kernels)*1.08
    axes[1, 1].set(xlabel="Native ns per input sample (bars: medians; dots: repeats)", xlim=(0, cost_limit),
                   title="D  Pure filter kernels, same compiler and input")
    for ax in axes.flat:
        ax.grid(axis="y", color="#d9dfe5", alpha=0.6, linewidth=0.6)
        ax.set_axisbelow(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.073, 0.91),
               ncol=3, frameon=False, fontsize=10, columnspacing=1.8)
    fig.text(0.08, 0.025, "Source: cycle-filter-comparison-results.json. Cost excludes demodulation, transport and tracking. Shared host; no browser claim.",
             fontsize=9, color="#555555")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160, facecolor="white")
    fig.savefig(args.output.with_suffix(".svg"), metadata={"Date": None}, facecolor="white")
    svg_path = args.output.with_suffix(".svg")
    svg_path.write_text("\n".join(line.rstrip() for line in svg_path.read_text().splitlines())+"\n", encoding="utf-8")
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
