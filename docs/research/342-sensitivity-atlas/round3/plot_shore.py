#!/usr/bin/env python3
"""Plot saved operational-field profiles and bounds without recomputing dynamics.

Usage:
    python plot_shore.py [SOURCE_DIRECTORY]

The source directory defaults to this script's directory and must contain
field-report.json. Both output files are written beside this script. Requires
matplotlib; no network access, field evaluation, or new measurements are used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


EPSILONS = (0.125, 0.25, 0.5)
COLORS = ("#6356B8", "#16877A", "#BC6B25")
INK = "#243447"
MUTED = "#526375"


def read_fields(source: Path) -> list[dict]:
    report = json.loads((source / "field-report.json").read_text())
    if report["version"] != "experimental-quartic-response-field/1":
        raise ValueError("Unsupported field-report version")
    fields = sorted(report["fields"], key=lambda field: field["epsilon"])
    if tuple(field["epsilon"] for field in fields) != EPSILONS:
        raise ValueError("Expected the recorded epsilon=0.125, 0.25, 0.5 comparison")
    for field in fields:
        if field["differential_checks"]["passed"] is not True:
            raise ValueError("Cannot present a field whose differential checks failed")
        profile = field["real_axis_profile"]
        if len(profile) != 401:
            raise ValueError("Expected the complete 401-point real-axis profile")
        if [profile[0]["real"], profile[-1]["real"]] != [-2.125, -1.875]:
            raise ValueError("Unexpected parameter-profile endpoints")
        if field["regional_bounds"]["rectangle"] != [
            [-2.125, -1.875],
            [-0.125, 0.125],
        ]:
            raise ValueError("Unexpected whole-rectangle bound domain")
    return fields


def style_profile(axis: plt.Axes) -> None:
    axis.axvline(0.0, color="#8592A1", linewidth=0.9, linestyle=":", zorder=0)
    axis.set_xlabel("Real parameter displacement, Re(c) + 2")
    axis.grid(axis="y", color="#DCE2E7", linewidth=0.6, zorder=0)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["bottom", "left"]].set_color("#91A0AE")
    axis.tick_params(colors=MUTED)


def plot_report(source: Path, destination: Path) -> None:
    fields = read_fields(source)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 12,
            "axes.labelcolor": INK,
            "text.color": INK,
            "svg.fonttype": "none",
            "svg.hashsalt": "fractalsync-quartic-response-field-round3",
        }
    )
    figure, axes = plt.subplots(2, 2, figsize=(13.5, 9.6))
    figure.subplots_adjust(
        left=0.075, right=0.965, bottom=0.17, top=0.85, wspace=0.26, hspace=0.51
    )
    figure.suptitle(
        "A smooth response field through c = −2",
        x=0.075,
        y=0.97,
        ha="left",
        fontsize=20,
    )
    figure.text(
        0.075,
        0.925,
        "Fixed reciprocal floors; profiles and whole-rectangle bounds from the saved Rust experiment",
        fontsize=11,
        color=MUTED,
    )

    gain_axis, gradient_axis = axes[0]
    for field, color in zip(fields, COLORS, strict=True):
        profile = field["real_axis_profile"]
        x = [sample["real"] + 2.0 for sample in profile]
        label = f"ε = {field['epsilon']:g}"
        gain_axis.plot(
            x,
            [sample["quartic_gain"] for sample in profile],
            color=color,
            linewidth=2.1,
            label=label,
        )
        gradient_axis.plot(
            x,
            [sample["quartic_gradient_x"] for sample in profile],
            color=color,
            linewidth=1.9,
            label=label,
        )
    for axis in (gain_axis, gradient_axis):
        style_profile(axis)
        axis.set_xlim(-0.125, 0.125)
        axis.set_xticks([-0.1, -0.05, 0.0, 0.05, 0.1])
    gain_axis.set_title("Quartic gain: finite peak, adjustable width", loc="left", pad=12)
    gain_axis.set_ylabel("Effective gain K")
    gain_axis.set_ylim(0.0, 8.7)
    gain_axis.legend(frameon=False, loc="upper left", fontsize=10)
    gain_axis.annotate(
        "Peak gain = 1 / ε",
        (0.0, fields[0]["shore"]["gain"]),
        xytext=(0.035, 7.7),
        fontsize=10,
        arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.8},
    )
    gradient_axis.set_title("Quartic gradient: continuous through zero", loc="left", pad=12)
    gradient_axis.set_ylabel("∂ log K / ∂ Re(c)")
    gradient_axis.axhline(0.0, color="#A8B3BE", linewidth=0.7, zorder=0)
    gradient_axis.scatter([0.0], [0.0], color=INK, s=22, zorder=5)

    comparison_axis = axes[1, 0]
    selected = fields[1]
    profile = selected["real_axis_profile"]
    comparison_axis.plot(
        [sample["real"] + 2.0 for sample in profile],
        [sample["quartic_gradient_x"] for sample in profile],
        color=COLORS[1],
        linewidth=2.3,
        label="Quartic floor",
    )
    # Keep the two quadratic sides separate. The undefined central derivative
    # must not become a line across the jump through ordinary interpolation.
    for side, label in [(-1, "Quadratic floor"), (1, None)]:
        samples = [sample for sample in profile if side * (sample["real"] + 2.0) > 0.0]
        comparison_axis.plot(
            [sample["real"] + 2.0 for sample in samples],
            [sample["quadratic_gradient_x"] for sample in samples],
            color="#6C6471",
            linewidth=1.9,
            linestyle="--",
            label=label,
        )
    limits = selected["cusp_comparison"]
    for value in (limits["quadratic_left_limit"], limits["quadratic_right_limit"]):
        comparison_axis.scatter(
            [0.0],
            [value],
            facecolors="white",
            edgecolors="#6C6471",
            linewidths=1.5,
            s=42,
            zorder=6,
        )
    comparison_axis.scatter([0.0], [0.0], color=COLORS[1], s=28, zorder=6)
    style_profile(comparison_axis)
    comparison_axis.set_xlim(-0.03, 0.03)
    comparison_axis.set_ylim(-55.0, 55.0)
    comparison_axis.set_xticks([-0.03, -0.015, 0.0, 0.015, 0.03])
    comparison_axis.set_ylabel("∂ log K / ∂ Re(c)")
    comparison_axis.set_title("Same ε = 0.25: a cusp versus a smooth gradient", loc="left", pad=28)
    comparison_axis.legend(frameon=False, loc="upper right", fontsize=10)
    comparison_axis.text(
        0.0,
        1.015,
        "Open circles: incompatible quadratic one-sided limits at c = −2",
        transform=comparison_axis.transAxes,
        fontsize=9,
        color=MUTED,
        va="bottom",
    )

    condition_axis = axes[1, 1]
    positions = [0, 1, 2]
    endpoint = [abs(field["shore"]["hessian"][0][0]) for field in fields]
    regional = [field["regional_bounds"]["hessian_norm"]["upper_binary64"] for field in fields]
    bars1 = condition_axis.bar(
        [x - 0.18 for x in positions], endpoint, width=0.33, color="#355A78", label="At c = −2"
    )
    bars2 = condition_axis.bar(
        [x + 0.18 for x in positions],
        regional,
        width=0.33,
        color="#B4C1CC",
        label="Whole-rectangle upper bound",
    )
    condition_axis.set_yscale("log")
    condition_axis.set_ylim(100.0, 500_000.0)
    condition_axis.set_xticks(positions, [f"{epsilon:g}" for epsilon in EPSILONS])
    condition_axis.set_xlabel("Reciprocal floor ε")
    condition_axis.set_ylabel("Hessian operator norm of log K")
    condition_axis.set_title("Higher floors reduce spatial conditioning costs", loc="left", pad=12)
    condition_axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    condition_axis.grid(axis="y", which="major", color="#DCE2E7", linewidth=0.6)
    condition_axis.set_axisbelow(True)
    condition_axis.spines[["top", "right"]].set_visible(False)
    condition_axis.spines[["bottom", "left"]].set_color("#91A0AE")
    condition_axis.legend(frameon=False, fontsize=9, loc="upper right")
    for bars in (bars1, bars2):
        for bar in bars:
            value = bar.get_height()
            condition_axis.text(
                bar.get_x() + bar.get_width() / 2.0,
                value * 1.12,
                f"≈{value:,.0f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=INK,
            )

    figure.text(
        0.075,
        0.105,
        "Regional bounds cover Re(c) ∈ [−2.125, −1.875], Im(c) ∈ [−0.125, 0.125].  "
        "Profiles show the real axis.",
        fontsize=10,
        color=MUTED,
    )
    figure.text(
        0.075,
        0.067,
        "These are operational-field values and mathematical derivative bounds. "
        "They do not certify natural Julia sensitivity through the Shore.",
        fontsize=9.5,
        color=MUTED,
    )
    figure.text(
        0.075,
        0.032,
        "The positive floor controls gain and smoothness width; smaller floors remain smooth "
        "but demand finer spatial resolution. Bounds exclude IEEE evaluation error.",
        fontsize=9.3,
        color=MUTED,
    )
    svg_path = destination / "shore-field.svg"
    figure.savefig(svg_path, metadata={"Date": None})
    # Matplotlib emits harmless trailing spaces inside multiline path data.
    # Normalize the text artifact so generated evidence passes git diff --check.
    svg_path.write_text(
        "\n".join(line.rstrip() for line in svg_path.read_text().splitlines()) + "\n"
    )
    figure.savefig(destination / "shore-field.png", dpi=180, metadata={"Software": "FractalSync saved-report plot"})
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    destination = Path(__file__).resolve().parent
    plot_report(args.source, destination)
    print(destination / "shore-field.svg")
    print(destination / "shore-field.png")


if __name__ == "__main__":
    main()
