#!/usr/bin/env python3
"""Plot the saved legacy and combined atlas leaf partitions without recomputation.

Usage:
    python plot_coverage.py [SOURCE_DIRECTORY]

SOURCE_DIRECTORY defaults to this script's directory. Each source case needs
NAME.atlas.json and NAME.report.json. The SVG and PNG are written beside this
script. Requires matplotlib; no network access or atlas construction is used.
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path
from typing import TypedDict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle


class Leaf(TypedDict):
    bounds: list[list[float]]
    status: str


class CaseData(TypedDict):
    name: str
    bounds: list[list[float]]
    leaves: list[Leaf]
    coverage: float
    accepted: int
    unresolved: int
    query_status: str


CASES = ("legacy", "combined")
COLORS = {"accepted": "#16877A", "unresolved": "#ECEAE5"}
EDGE = "#455365"
VERTICAL_EXAGGERATION = 3.0


def area(bounds: list[list[float]]) -> Fraction:
    """Exact rectangle area for the binary64 endpoints stored in the artifact."""
    return (Fraction(bounds[0][1]) - Fraction(bounds[0][0])) * (
        Fraction(bounds[1][1]) - Fraction(bounds[1][0])
    )


def read_case(source: Path, name: str) -> CaseData:
    artifact = json.loads((source / f"{name}.atlas.json").read_text())
    report = json.loads((source / f"{name}.report.json").read_text())
    if report["build_outcome"] != "completed" or report["name"] != name:
        raise ValueError(f"{name}: expected a completed matching case report")
    if artifact["config"] != report["configuration"]:
        raise ValueError(f"{name}: artifact and report configurations differ")
    if artifact["version"] != report["version"]:
        raise ValueError(f"{name}: artifact and report versions differ")
    if artifact["config"]["chart"] != "cartesian":
        raise ValueError(f"{name}: this plot requires Cartesian artifact bounds")
    expected_configuration = {
        "residual_tolerance": 0.02,
        "max_leaves": 16,
        "max_tile_depth": 6,
        "max_boundary_depth": 8,
        "max_boundary_segments": 64,
        "max_prefixes": 127,
        "max_address_depth": 12,
        "enclosure_method": "box" if name == "legacy" else "centered_taylor",
        "refinement_order": "depth_first" if name == "legacy" else "largest_area_first",
        "motion_domain": "common_disk" if name == "legacy" else "pointwise_disks",
    }
    for field, expected in expected_configuration.items():
        if artifact["config"][field] != expected:
            raise ValueError(f"{name}: {field} does not match the labeled experiment")
    bounds = artifact["config"]["bounds"]
    leaves: list[Leaf] = []
    for node in artifact["nodes"]:
        status = node["kind"]["status"]
        if status == "split":
            continue
        if status not in COLORS:
            raise ValueError(f"{name}: unsupported leaf status {status!r}")
        leaves.append({"bounds": node["bounds"], "status": status})
    accepted = sum(leaf["status"] == "accepted" for leaf in leaves)
    unresolved = len(leaves) - accepted
    accepted_area = sum(
        (area(leaf["bounds"]) for leaf in leaves if leaf["status"] == "accepted"),
        start=Fraction(0),
    )
    coverage = float(accepted_area / area(bounds))
    statistics = report["statistics"]
    if (
        coverage != statistics["accepted_chart_area_fraction"]
        or accepted != statistics["accepted_leaves"]
        or unresolved != statistics["unresolved_leaves"]
    ):
        raise ValueError(f"{name}: leaf data do not match reported coverage/counts")
    query = report["minus_ten_query"]
    if query["parameter"] != [-10.0, 0.0] or query["status"] not in (
        "accepted",
        "refused",
    ):
        raise ValueError(f"{name}: missing the expected c=-10 query fixture")
    return {
        "name": name,
        "bounds": bounds,
        "leaves": leaves,
        "coverage": coverage,
        "accepted": accepted,
        "unresolved": unresolved,
        "query_status": query["status"],
    }


def plot_coverage(source: Path, destination: Path) -> None:
    cases = [read_case(source, name) for name in CASES]
    if cases[0]["bounds"] != cases[1]["bounds"]:
        raise ValueError("The two cases must use the same parameter corridor")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "svg.fonttype": "none",
            "svg.hashsalt": "fractalsync-sensitivity-atlas-round2",
        }
    )
    figure, axes = plt.subplots(2, 1, figsize=(12.8, 7.6), sharex=True, sharey=True)
    figure.subplots_adjust(left=0.075, right=0.97, bottom=0.22, top=0.84, hspace=0.59)
    figure.suptitle("Coverage of the saved corridor atlas", x=0.075, ha="left", y=0.96, fontsize=18)
    figure.text(
        0.075,
        0.914,
        "Same corridor, residual tolerance 0.02, and configured search budgets (16-leaf cap)",
        color="#455365",
        fontsize=11,
    )

    descriptions = {
        "legacy": "Box enclosure · depth-first refinement · common-disk guard",
        "combined": "Centered Taylor enclosure · largest-area-first refinement · pointwise-disk guard",
    }
    for axis, case in zip(axes, cases, strict=True):
        for leaf in case["leaves"]:
            (left, right), (bottom, top) = leaf["bounds"]
            axis.add_patch(
                Rectangle(
                    (left, bottom),
                    right - left,
                    top - bottom,
                    facecolor=COLORS[leaf["status"]],
                    edgecolor=EDGE,
                    linewidth=0.7,
                )
            )
        axis.scatter([-10.0], [0.0], marker="D", s=37, color="#111827", zorder=5)
        axis.annotate(
            f"c = −10: {case['query_status']}",
            (-10.0, 0.0),
            xytext=(10, 11),
            textcoords="offset points",
            fontsize=10,
            color="#111827",
            bbox={"facecolor": "white", "alpha": 0.92, "edgecolor": "none", "pad": 3},
        )
        axis.set_xlim(case["bounds"][0])
        axis.set_ylim(case["bounds"][1])
        axis.set_aspect(VERTICAL_EXAGGERATION, adjustable="box")
        axis.set_ylabel("Im(c)")
        axis.set_yticks([-0.25, 0.0, 0.25])
        axis.set_xticks(range(-12, -2))
        axis.tick_params(axis="x", labelbottom=True)
        axis.set_title(case["name"].capitalize(), loc="left", pad=29, fontweight="bold")
        axis.set_title(
            f"{100 * case['coverage']:g}% accepted area"
            f"  |  {case['accepted']} accepted / {case['unresolved']} unresolved leaves",
            loc="right",
            pad=29,
            fontsize=11,
        )
        axis.text(
            0.0,
            1.065,
            descriptions[case["name"]],
            transform=axis.transAxes,
            fontsize=10,
            color="#455365",
        )
        for spine in axis.spines.values():
            spine.set_color(EDGE)
    axes[-1].set_xlabel("Re(c)")

    figure.legend(
        handles=[
            Patch(facecolor=COLORS["accepted"], edgecolor=EDGE, label="Accepted leaf"),
            Patch(facecolor=COLORS["unresolved"], edgecolor=EDGE, label="Unresolved leaf"),
            Line2D([], [], color="#111827", marker="D", linestyle="none", label="Query at c = −10"),
        ],
        loc="lower left",
        bbox_to_anchor=(0.068, 0.102),
        ncols=3,
        frameon=False,
        fontsize=10,
    )
    figure.text(
        0.075,
        0.076,
        "Rectangles use the exact saved leaf bounds. Vertical scale is exaggerated 3× in both panels.",
        fontsize=10,
        color="#455365",
    )
    figure.text(
        0.075,
        0.041,
        "Statuses and query outcomes come from the saved Rust results; this figure does not assess derivative accuracy or runtime speed.",
        fontsize=9,
        color="#455365",
    )
    destination.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination / "coverage.svg", metadata={"Date": None})
    figure.savefig(destination / "coverage.png", dpi=180)
    plt.close(figure)


def main() -> None:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_directory", nargs="?", type=Path, default=directory)
    arguments = parser.parse_args()
    plot_coverage(arguments.source_directory, directory)
    print(directory / "coverage.svg")
    print(directory / "coverage.png")


if __name__ == "__main__":
    main()
