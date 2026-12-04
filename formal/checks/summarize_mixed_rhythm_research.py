"""Aggregate frozen mixed-rhythm experiments without choosing new model settings."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from mixed_rhythm_fixtures import FIXTURE_NAMES
from mixed_rhythm_models import FAMILIES, ModelConfig


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_index(path: Path, protocol: dict) -> dict:
    index = json.loads(path.read_text())
    if index["status"] != "completed" or not index["producer_sources_unchanged_during_run"]:
        raise ValueError(f"Incomplete or changed-source experiment: {path}")
    for name, value in index["source_sha256"].items():
        if protocol["source_sha256"][name] != value:
            raise ValueError(f"Producer differs from frozen protocol: {name}")
    if index["config"] != protocol["config"]:
        raise ValueError(f"Configuration differs from frozen protocol: {path}")
    if any(e["status"] != "completed" for e in index["experiments"]):
        raise ValueError(f"A failed experiment must not be silently dropped: {path}")
    return index


def aggregate(entries: list[dict]) -> dict:
    count = sum(e["matched_forecasts"]["mature_origins"] for e in entries)
    if count == 0:
        raise ValueError("No matured forecast origins")
    def mean(key: str) -> float:
        return sum(e["matched_forecasts"][key]*e["matched_forecasts"]["mature_origins"] for e in entries)/count
    losses = {name: sum(e["matched_forecasts"]["mature_origin_model_nmse"][name]*
                       e["matched_forecasts"]["mature_origins"] for e in entries)/count
              for name in ("mean", "ar", *FAMILIES)}
    selected = mean("mature_selected_nmse")
    baseline = mean("mature_baseline_only_selector_nmse")
    states: Counter[str] = Counter()
    selections: Counter[str] = Counter()
    for entry in entries:
        states.update(entry["predictive_evidence_state_counts"])
        selections.update(entry["matched_forecasts"]["mature_selections"])
    return {"experiments": len(entries), "all_origins": sum(e["matched_forecasts"]["all_origins"] for e in entries),
            "mature_origins": count, "model_nmse": losses,
            "selected_nmse": selected, "baseline_selector_nmse": baseline,
            "selected_gain_vs_baseline_selector": (baseline-selected)/baseline,
            "evidence_state_counts": dict(states), "mature_selections": dict(selections),
            "seed_selected_gain_range": [min(e["matched_forecasts"]["mature_selected_relative_gain_vs_baseline_selector"] for e in entries),
                                         max(e["matched_forecasts"]["mature_selected_relative_gain_vs_baseline_selector"] for e in entries)]}


def special_diagnostics(directories: list[Path]) -> dict:
    alias_rows = []
    cubic_rows = []
    equality = []
    for directory in directories:
        index = json.loads((directory/"index.json").read_text())
        seed = index["seeds"][0]
        shared = json.loads((directory/f"seed{seed}_shared_3_4.json").read_text())
        uncoupled = json.loads((directory/f"seed{seed}_uncoupled_commensurate.json").read_text())
        equal = shared["observations"] == uncoupled["observations"] and shared["replay"] == uncoupled["replay"]
        if not equal:
            raise ValueError("Equivalent observation labels changed inference")
        equality.append({"seed": seed, "observations_and_complete_replay_equal": equal})
        detuned = json.loads((directory/f"seed{seed}_detuned_8pct.json").read_text())
        for record in detuned["replay"]["records"][3:]:
            fit = record["fits"]["periodic"]
            energy = np.asarray(fit["standardized_harmonic_coefficient_energy"][0])
            dominant = sorted(int(fit["orders"][0][i]) for i in np.argsort(energy)[-2:])
            f, slope = fit["parameters"]
            instantaneous = f*(1+slope*(record["time_seconds"]-fit["center_seconds"]))
            alias_rows.append({"seed": seed, "time_seconds": record["time_seconds"],
                               "dominant_orders": dominant, "template_harmonics": len(energy),
                               "midpoint_base_hz": f, "origin_base_hz": instantaneous})
        cubic = json.loads((directory/f"seed{seed}_shared_cubic.json").read_text())
        for record in cubic["replay"]["records"]:
            if record["predictive_evidence"]["outcome"] == "additional_phase_forecast_gain":
                cubic_rows.append({"seed": seed, "time_seconds": record["time_seconds"],
                                   "predictive_evidence": record["predictive_evidence"]})
    return {"equivalent_labels": equality, "detuned_8pct_periodic_aliases": alias_rows,
            "shared_cubic_additional_phase_decisions": cubic_rows}


def figures(summary: dict, directory: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    directory.mkdir(parents=True, exist_ok=True)
    labels = {
        "shared_3_4": "Exact 3:4",
        "detuned_1pct": "1% detuning from 3:4",
        "detuned_8pct": "8% detuning from 3:4",
        "unrelated": "Different changing trajectories",
        "shared_drift": "Common smooth drift",
        "shared_cubic": "Common cubic phase",
        "shape_change": "Changing pulse shape",
        "channel_change": "Changing channel mixture",
        "additive_12": "12-slot unequal accents",
        "additive_12_dense": "12-slot accents + dense grid",
        "weak_fundamental": "Weak fundamental",
        "absent_fundamental": "Absent fundamental",
        "rank_one": "Rank-one mixture",
        "one_absent": "One source absent",
        "colored_noise": "Colored noise only",
    }
    keys = list(labels)
    columns = ("periodic", "shared_pair", "two_phase", "selected")
    values = np.array([[
        (summary["held_out"][name]["selected_nmse"] if model == "selected" else
         summary["held_out"][name]["model_nmse"][model]) /
        summary["held_out"][name]["baseline_selector_nmse"] for model in columns] for name in keys])
    fig, ax = plt.subplots(figsize=(10.7, 8.8))
    image = ax.imshow(np.log2(values), cmap="RdYlGn_r",
                      norm=TwoSlopeNorm(vmin=-2, vcenter=0, vmax=1), aspect="auto")
    ax.set_xticks(range(4), ["Periodic template", "Shared pair", "Two trajectories", "Causal selector"])
    ax.set_yticks(range(len(keys)), [labels[k] for k in keys])
    for i in range(len(keys)):
        for j in range(4):
            ax.text(j, i, f"{values[i,j]:.2f}", ha="center", va="center", fontsize=10)
    ax.set_title("Held-out mixtures: prediction loss relative to the history baseline", loc="left", pad=17, weight="bold")
    color = fig.colorbar(image, ax=ax, fraction=.04, pad=.04, ticks=[-2, -1, 0, 1])
    color.ax.set_yticklabels(["0.25×", "0.5×", "1×", "2×"])
    color.set_label("Loss ratio; lower is better")
    fig.text(.02, .025, "Three held-out seeds; 45 mature forecasts per row. These compare representations, not causal clock labels.", fontsize=10)
    fig.tight_layout(rect=(0, .055, 1, 1))
    fig.savefig(directory/"mixed-rhythm-heldout-losses.png", dpi=180)
    plt.close(fig)

    states = ("one_phase_forecast_gain", "additional_phase_forecast_gain", "unresolved")
    state_labels = ("One-phase gain versus baseline", "Additional-phase gain", "Unresolved")
    colors = ("#287c8e", "#d67a28", "#aeb6be")
    fig, ax = plt.subplots(figsize=(11.0, 8.8))
    left = np.zeros(len(keys))
    for state, label, color in zip(states, state_labels, colors):
        counts = np.array([summary["held_out"][name]["evidence_state_counts"].get(state, 0) for name in keys])
        ax.barh(np.arange(len(keys)), counts, left=left, color=color, label=label)
        for i, count in enumerate(counts):
            if count:
                ax.text(left[i]+count/2, i, str(count), ha="center", va="center", fontsize=9,
                        color="white" if state != "unresolved" else "#18212a")
        left += counts
    ax.set_yticks(range(len(keys)), [labels[k] for k in keys])
    ax.invert_yaxis()
    ax.set_xlim(0, 45)
    ax.set_xlabel("Mature decisions across three held-out seeds")
    ax.set_title("Declared predictive evidence, including unresolved cases", loc="left", weight="bold", pad=17)
    ax.legend(loc="upper center", bbox_to_anchor=(.45, -.10), ncol=1, frameon=False)
    fig.text(.02, .018, "The shared cubic control still has one generative clock. Additional-phase states can reflect model misspecification.", fontsize=10)
    fig.tight_layout(rect=(0, .09, 1, 1))
    fig.savefig(directory/"mixed-rhythm-evidence-states.png", dpi=180)
    plt.close(fig)

    series = summary["native_full_series"]
    times = np.array([r["time_seconds"] for r in series])
    selected = np.array([r["selected_loss"] for r in series])
    baseline = np.array([r["baseline_loss"] for r in series])
    cumulative = np.arange(1, len(series)+1)
    fig, axes = plt.subplots(2, 1, figsize=(11.2, 6.7), sharex=True,
                            gridspec_kw={"height_ratios": [3, 1]})
    axes[0].plot(times, np.cumsum(selected)/cumulative, label="Mixed-model selector", color="#bd5735", lw=2)
    axes[0].plot(times, np.cumsum(baseline)/cumulative, label="Mean/AR selector", color="#287c8e", lw=2)
    axes[0].set_ylabel("Cumulative mean normalized squared error")
    axes[0].set_title("Schism full-recording audit: selected forecasts versus history", loc="left", weight="bold", pad=14)
    axes[0].grid(alpha=.2)
    axes[0].legend(frameon=False)
    categories = ("ar", "mean", "pulse", "periodic", "shared_pair", "two_phase")
    for index, name in enumerate(categories):
        mask = np.array([r["selected"] == name for r in series])
        axes[1].scatter(times[mask], np.full(int(mask.sum()), index), s=14)
    axes[1].set_yticks(range(len(categories)), ["AR", "Mean", "Pulse", "Periodic", "Shared", "Two phases"])
    axes[1].set_xlabel("Forecast origin in recording (seconds)")
    axes[1].grid(axis="x", alpha=.2)
    axes[1].set_xlim(0, 405)
    fig.text(.015, .015, "193 mature forecasts. Full-recording scope was added after the four fixed contexts; parameters remained frozen.", fontsize=9.5)
    fig.tight_layout(rect=(0, .045, 1, 1))
    fig.savefig(directory/"schism-mixed-model-full-audit.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis_directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--figures", type=Path)
    args = parser.parse_args()
    protocol_path = Path(__file__).with_name("mixed-rhythm-protocol.json")
    protocol = json.loads(protocol_path.read_text())
    if json.loads(json.dumps(asdict(ModelConfig()))) != protocol["config"]:
        raise ValueError("Current defaults differ from frozen protocol")
    directories = [args.analysis_directory/f"mixed-heldout-{seed}" for seed in protocol["held_out_seeds"]]
    held_indexes = [read_index(path/"index.json", protocol) for path in directories]
    development = read_index(args.analysis_directory/"mixed-development/index.json", protocol)
    native = read_index(args.analysis_directory/"mixed-native/index.json", protocol)
    full_native_index = read_index(args.analysis_directory/"mixed-native-full/index.json", protocol)
    full_native = json.loads((args.analysis_directory/"mixed-native-full/native_full_recording.json").read_text())
    baseline_losses = {r["origin"]: r["loss"] for r in full_native["matched_forecasts"]["baseline_only_selector_records"]}
    series = [{"origin": r["origin"], "time_seconds": r["time_seconds"],
               "selected": r["selected"], "selected_loss": r["selected_loss"],
               "baseline_loss": baseline_losses[r["origin"]],
               "evidence_state": r["predictive_evidence"]["outcome"]}
              for r in full_native["replay"]["records"] if r["origin"] in baseline_losses]
    held_out = {name: aggregate([e for index in held_indexes for e in index["experiments"] if e["name"] == name])
                for name in FIXTURE_NAMES}
    paths = [d/"index.json" for d in directories]+[args.analysis_directory/"mixed-development/index.json",
             args.analysis_directory/"mixed-native/index.json", args.analysis_directory/"mixed-native-full/index.json"]
    summary = {
        "schema": "mixed-rhythm-research-summary/1",
        "protocol_sha256": digest(protocol_path), "frozen_producer_sha256": protocol["source_sha256"],
        "summarizer_sha256": digest(Path(__file__)),
        "held_out_seeds": protocol["held_out_seeds"], "config": protocol["config"],
        "held_out": held_out,
        "development": {e["name"]: aggregate([e]) for e in development["experiments"]},
        "native_contexts": {e["name"]: aggregate([e]) for e in native["experiments"]},
        "native_full_recording": aggregate(full_native_index["experiments"]),
        "native_full_scope": full_native_index["evaluation_scope"],
        "native_full_series": series,
        "special_diagnostics": special_diagnostics(directories),
        "index_sha256": {str(p.relative_to(args.analysis_directory)): digest(p) for p in paths},
        "interpretation": "Seed averages and descriptive ranges, not confidence intervals. No causal labels are classified.",
        "posthoc_rate_fields": "Original frozen runner nominal-rate tie diagnostics are superseded by mixed-rate-score-corrections.json; they are not used in this summary.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False)+"\n")
    if args.figures:
        figures(summary, args.figures)
    for name, row in held_out.items():
        print(name, json.dumps({"loss": row["model_nmse"], "selected": row["selected_nmse"],
                               "baseline": row["baseline_selector_nmse"], "states": row["evidence_state_counts"]}))
    print(str(args.output))


if __name__ == "__main__":
    main()
