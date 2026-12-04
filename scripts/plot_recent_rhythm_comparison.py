"""Compare Rust-emitted legacy/recent rhythm captures, including a fixed failure.

No signal processing, mode selection, phase fitting, or scoring runs here.
The baseline JSONL counts are checked by the shared benchmark plot reader.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from plot_native_rhythm_evaluation import (
    AMBER, BLUE, GRAY, INK, LIGHT, MISSING, RED,
    frequency_series, read_inputs, scoring_window, truth_series,
)


def support_cases(path: Path, expected_profile: str) -> dict:
    report = json.loads(path.read_text())
    protocol = report["protocol"]
    if (protocol["version"] != "native-rhythm-evaluation/2"
            or protocol["suite"] != "support"
            or protocol["provider"]["profile"] != expected_profile
            or not protocol["provider"]["native_recipe_applicable"]):
        raise ValueError("expected an unmodified native support-suite capture")
    return {case["case_id"]: case for case in report["cases"]}


def plot(args: argparse.Namespace) -> None:
    old_cases, old_rows = read_inputs(args.legacy_summary, args.legacy_trace)
    new_cases, new_rows = read_inputs(args.recent_summary, args.recent_trace)
    old_support = support_cases(args.support_legacy, "legacy")
    new_support = support_cases(args.support_recent, "recent")
    for path, profile in ((args.legacy_summary, "legacy"), (args.recent_summary, "recent")):
        provider = json.loads(path.read_text())["protocol"]["provider"]
        if provider["profile"] != profile or not provider["native_recipe_applicable"]:
            raise ValueError("comparison requires the declared native profiles")
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#A0AAB4", "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "svg.hashsalt": "fractal-sync-recent-rhythm-comparison-v1",
    })
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.4))
    fig.subplots_adjust(left=.075, right=.98, top=.84, bottom=.19, hspace=.53, wspace=.23)
    fig.text(.075, .96, "Recent rhythmic evidence: gains and limits", fontsize=21, weight="semibold")
    fig.text(.075, .925, "Same controlled PCM, authored selectors and scoring · legacy q = 4 versus recent q = 1 + three-cycle qualification",
             fontsize=10.8, color=GRAY)
    fig.text(.075, .89, "Recent evidence remains an explicit experimental option; the editor default is unchanged.",
             fontsize=11, color=INK)

    panels = [
        (axes[0, 0], "tempo_step_2_to_2_7hz_broad", "A   2 → 2.7 Hz step", "after_step", (12, 36)),
        (axes[0, 1], "smooth_chirp_2_to_3hz_broad", "B   2 → 3 Hz ramp", "changing_frequency", (10, 34)),
    ]
    for ax, case_id, title, window, limits in panels:
        ax.set_title(title, loc="left", weight="semibold", fontsize=12, pad=12)
        frequency_series(ax, old_rows[case_id], color=GRAY, label="Legacy")
        frequency_series(ax, new_rows[case_id], color=BLUE, label="Recent")
        truth_series(ax, new_rows[case_id])
        ax.set_xlim(*limits)
        ax.set_ylim(1.7, 3.2)
        ax.set_ylabel("Selected temporal frequency (Hz)")
        ax.set_xlabel("Observation time (s)")
        ax.grid(color=LIGHT)
        ax.set_axisbelow(True)
        ax.legend(loc="upper left", ncol=3, frameon=False, fontsize=9, columnspacing=1)
        old = scoring_window(old_cases[case_id], window)
        new = scoring_window(new_cases[case_id], window)
        ax.text(.02, .045,
                f"Within 5%, [{old['window']['start_seconds']:g},{old['window']['end_seconds']:g}) s: "
                f"legacy {old['frequency_correct_selected']} / {old['opportunities']}; "
                f"recent {new['frequency_correct_selected']} / {new['opportunities']}",
                transform=ax.transAxes, fontsize=9,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9})

    gap = axes[1, 0]
    gap.set_title("C   Silence release and delayed reacquisition", loc="left", weight="semibold", fontsize=12, pad=12)
    for rows, color, label in ((old_rows, GRAY, "Legacy"), (new_rows, BLUE, "Recent")):
        values = rows["interruption_2hz_narrow"]
        gap.plot([row["available_time_seconds"] for row in values],
                 [row["executed_value"] for row in values], color=color, label=label, linewidth=1.2)
    gap.axvspan(16, 20, color=RED, alpha=.1, label="Exact zero PCM")
    gap.set_xlim(14, 27)
    gap.set_ylim(-.03, 1.4)
    gap.set_ylabel("Executed source scalar")
    gap.set_xlabel("Reference delivery time (s)")
    gap.grid(axis="y", color=LIGHT)
    gap.legend(loc="upper left", ncol=3, frameon=False, fontsize=8.7, columnspacing=.9)
    old_gap = scoring_window(old_cases["interruption_2hz_narrow"], "zero_pcm_gap")
    new_gap = scoring_window(new_cases["interruption_2hz_narrow"], "zero_pcm_gap")
    gap.text(.02, .84,
             f"Selected in gap: {old_gap['delivery_occupancy']['selected_seconds']:.3f} s → "
             f"{new_gap['delivery_occupancy']['selected_seconds']:.3f} s",
             transform=gap.transAxes, fontsize=9, color=RED)

    mixture = axes[1, 1]
    mixture.set_title("D   Shared carrier: weaker rhythm is lost", loc="left", weight="semibold", fontsize=12, pad=12)
    labels, metrics = [], []
    for selector, title in (("high", "3 Hz selector"), ("broad", "Broad selector")):
        name = f"shared_carrier_dual_2_3hz_10_to_1_{selector}"
        for profile, cases in (("Legacy", old_support), ("Recent", new_support)):
            labels.append(f"{title}\n{profile}")
            metrics.append(scoring_window(cases[name], "held_out"))
    bottom = [0.0] * len(metrics)
    for status, color, label in (("selected", BLUE, "Selected"), ("ambiguous", AMBER, "Ambiguous"),
                                  ("missing", MISSING, "Missing")):
        values = [window["status_counts"][status] / window["opportunities"] for window in metrics]
        mixture.bar(range(len(metrics)), values, bottom=bottom, color=color, width=.63, label=label)
        bottom = [a + b for a, b in zip(bottom, values)]
    mixture.set_xticks(range(len(labels)), labels, fontsize=9)
    mixture.set_ylim(0, 1.2)
    mixture.set_yticks([0, .5, 1])
    mixture.yaxis.set_major_formatter(PercentFormatter(1))
    mixture.set_ylabel("Share of held-out observations")
    mixture.legend(loc="upper center", ncol=3, frameon=False, fontsize=9, columnspacing=.9)
    mixture.text(.5, -.28, "Two active components, 10:1 modulation amplitudes.\nBoth rates are present; recent reports only one.",
                 transform=mixture.transAxes, ha="center", fontsize=9.1, color=RED)

    fig.text(.075, .075, "Broken frequency lines retain abstentions. Selection counts use every observation, including missing and ambiguous states.",
             fontsize=9, color=GRAY)
    fig.text(.075, .052, "Recent qualification cannot restore a candidate the shorter-memory bank failed to resolve. These are AM controls, not beat annotations.",
             fontsize=9, color=GRAY)
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    svg = args.destination.with_suffix(".svg")
    fig.savefig(svg, metadata={"Date": None, "Creator": "FractalSync recent rhythm comparison"})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    fig.savefig(args.destination.with_suffix(".png"), dpi=145,
                metadata={"Software": "FractalSync recent rhythm comparison"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("legacy_summary", type=Path)
    parser.add_argument("legacy_trace", type=Path)
    parser.add_argument("recent_summary", type=Path)
    parser.add_argument("recent_trace", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--support-legacy", type=Path, required=True)
    parser.add_argument("--support-recent", type=Path, required=True)
    plot(parser.parse_args())
