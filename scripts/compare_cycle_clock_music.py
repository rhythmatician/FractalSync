"""Compare reports from the Rust full-recording CycleBank replay example.

Python only aggregates already-emitted predictions and records provenance.
Every phase extrapolation and crossing query is made by Rust. Raw audio and
decoded PCM remain local; the published artifacts contain numerical diagnostics.

Decode all native-rate stereo PCM, without resampling, for example::

    ffmpeg -i input.mp3 -map 0:a:0 -af 'pan=mono|c0=0.5*c0+0.5*c1' \
        -c:a pcm_f32le -f f32le native-mono.f32le

Build the identical ``cycle_clock_music_replay`` example against each source
revision, then run each binary on that PCM and native sample rate. Finally::

    python scripts/compare_cycle_clock_music.py --audio input.mp3 \
        --pcm native-mono.f32le --baseline old.json --candidate new.json \
        --baseline-source ../baseline --candidate-source . \
        --baseline-binary old-replay --candidate-binary new-replay \
        --output formal/checks/cycle-clock-music-schism.json

The JSON summary references deterministic gzip companions containing the full
numerical reports, including every onset-evaluation opportunity and the mode
trace sampled every eight hops. Runtime measurements stay in the summary.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import statistics
import subprocess
from collections import Counter
from pathlib import Path
from typing import TypeAlias

Json: TypeAlias = None | bool | int | float | str | list["Json"] | dict[str, "Json"]


def mapping(value: Json) -> dict[str, Json]:
    if not isinstance(value, dict):
        raise TypeError("expected JSON object")
    return value


def array(value: Json) -> list[Json]:
    if not isinstance(value, list):
        raise TypeError("expected JSON array")
    return value


def number(value: Json) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("expected JSON number")
    return float(value)


def read_json(path: Path) -> dict[str, Json]:
    return mapping(json.loads(path.read_text()))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    index = probability * (len(ordered) - 1)
    lo, hi = math.floor(index), math.ceil(index)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def errors(values: list[float]) -> dict[str, Json]:
    if not values:
        return {"count": 0, "mean_seconds": None, "rmse_seconds": None,
                "median_absolute_seconds": None, "p90_absolute_seconds": None,
                "p95_absolute_seconds": None, "within_20ms": None,
                "within_30ms": None, "within_40ms": None}
    absolute = [abs(x) for x in values]
    return {"count": len(values), "mean_seconds": statistics.mean(values),
            "rmse_seconds": math.sqrt(statistics.mean(x * x for x in values)),
            "median_absolute_seconds": statistics.median(absolute),
            "p90_absolute_seconds": quantile(absolute, 0.9),
            "p95_absolute_seconds": quantile(absolute, 0.95),
            "within_20ms": sum(x <= .02 for x in absolute) / len(values),
            "within_30ms": sum(x <= .03 for x in absolute) / len(values),
            "within_40ms": sum(x <= .04 for x in absolute) / len(values)}


def rows(report: dict[str, Json]) -> list[dict[str, Json]]:
    return [mapping(row) for row in array(mapping(report["evaluation"])["predictions"])]


def collect_errors(selected: list[dict[str, Json]], field: str) -> list[float]:
    return [number(row[field]) for row in selected if row[field] is not None]


def cycle_errors(selected: list[dict[str, Json]], field: str) -> dict[str, Json]:
    """Use each current snapshot's period for its forecast and both controls."""
    values = [number(row[field]) * number(row["frequency_hz"])
              for row in selected if row[field] is not None]
    if not values:
        return {"count": 0, "mean_cycles": None, "rmse_cycles": None,
                "median_absolute_cycles": None, "p90_absolute_cycles": None,
                "p95_absolute_cycles": None, "within_one_sixteenth_cycle": None,
                "within_one_eighth_cycle": None}
    absolute = [abs(x) for x in values]
    return {"count": len(values), "mean_cycles": statistics.mean(values),
            "rmse_cycles": math.sqrt(statistics.mean(x * x for x in values)),
            "median_absolute_cycles": statistics.median(absolute),
            "p90_absolute_cycles": quantile(absolute, .9),
            "p95_absolute_cycles": quantile(absolute, .95),
            "within_one_sixteenth_cycle": sum(x <= 1 / 16 for x in absolute) / len(values),
            "within_one_eighth_cycle": sum(x <= 1 / 8 for x in absolute) / len(values)}


def summarize(report: dict[str, Json]) -> dict[str, Json]:
    opportunities = rows(report)
    by_horizon: list[Json] = []
    for horizon in array(mapping(report["protocol"])["horizons_ms"]):
        selected = [row for row in opportunities if row["horizon_ms"] == horizon]
        predicted = [row for row in selected if row["status"] == "predicted"]
        status_counts: dict[str, Json] = {
            key: value for key, value in Counter(str(row["status"]) for row in selected).items()
        }
        frozen_intersection = [row for row in predicted if row["frozen_rate_error_seconds"] is not None]
        by_horizon.append({
            "horizon_ms": horizon, "opportunities": len(selected),
            "predictions": len(predicted),
            "coverage": len(predicted) / len(selected) if selected else None,
            "status_counts": status_counts,
            "current_clock": errors(collect_errors(predicted, "error_seconds")),
            "current_clock_cycle_error": cycle_errors(predicted, "error_seconds"),
            "half_turn_reference_control": errors(collect_errors(predicted, "half_turn_control_error_seconds")),
            "half_turn_reference_control_cycle_error": cycle_errors(predicted, "half_turn_control_error_seconds"),
            "current_vs_frozen_same_opportunities": {
                "count": len(frozen_intersection),
                "current_clock": errors(collect_errors(frozen_intersection, "error_seconds")),
                "current_clock_cycle_error": cycle_errors(frozen_intersection, "error_seconds"),
                "frozen_calibration_clock": errors(collect_errors(frozen_intersection, "frozen_rate_error_seconds")),
                "frozen_calibration_clock_cycle_error": cycle_errors(frozen_intersection, "frozen_rate_error_seconds"),
            },
        })
    continuity = dict(mapping(report["continuity"]))
    for key in ("trace", "mode_lifetimes", "trace_columns", "trace_mode_columns"):
        continuity.pop(key)
    continuity["mode_identity_count"] = len(array(mapping(report["continuity"])["mode_lifetimes"]))
    ticks = number(report["tick_count"])
    continuity["eligible_tick_fraction"] = number(continuity["eligible_tick_count"]) / ticks
    continuity["stable_relation_tick_fraction"] = number(continuity["stable_relation_tick_count"]) / ticks
    return {"cycle_bank_version": report["cycle_bank_version"],
            "timing": report["timing"], "continuity": continuity,
            "windows": mapping(report["evaluation"])["windows"],
            "onset_prediction": by_horizon}


def matched(baseline: dict[str, Json], candidate: dict[str, Json]) -> list[Json]:
    def key(row: dict[str, Json]) -> tuple[int, int]:
        return int(number(row["event_sample"])), int(number(row["horizon_ms"]))

    old = {key(row): row for row in rows(baseline)}
    new = {key(row): row for row in rows(candidate)}
    if old.keys() != new.keys():
        raise ValueError("baseline and candidate have different evaluation opportunities")
    result: list[Json] = []
    for horizon in array(mapping(baseline["protocol"])["horizons_ms"]):
        common = [k for k in old if k[1] == horizon
                  and old[k]["status"] == "predicted" and new[k]["status"] == "predicted"]
        if any(old[k]["origin_sample"] != new[k]["origin_sample"] for k in common):
            raise ValueError("paired predictions do not share the same origin")
        frozen_common = [k for k in common if old[k]["frozen_rate_error_seconds"] is not None
                         and new[k]["frozen_rate_error_seconds"] is not None]
        frozen_controls: dict[str, Json] = {"common_predictions": len(frozen_common)}
        for name, forecasts in (("baseline", old), ("candidate", new)):
            selected = [forecasts[k] for k in frozen_common]
            frozen_controls[name + "_current_clock"] = errors(collect_errors(selected, "error_seconds"))
            frozen_controls[name + "_current_clock_cycle_error"] = cycle_errors(selected, "error_seconds")
            frozen_controls[name + "_frozen_clock"] = errors(collect_errors(selected, "frozen_rate_error_seconds"))
            frozen_controls[name + "_frozen_clock_cycle_error"] = cycle_errors(selected, "frozen_rate_error_seconds")
        result.append({"horizon_ms": horizon, "common_predictions": len(common),
                       "common_event_samples": [k[0] for k in common],
                       "baseline": errors([number(old[k]["error_seconds"]) for k in common]),
                       "candidate": errors([number(new[k]["error_seconds"]) for k in common]),
                       "baseline_cycle_error": cycle_errors([old[k] for k in common], "error_seconds"),
                       "candidate_cycle_error": cycle_errors([new[k] for k in common], "error_seconds"),
                       "baseline_half_turn_control": errors([
                           number(old[k]["half_turn_control_error_seconds"]) for k in common]),
                       "baseline_half_turn_control_cycle_error": cycle_errors(
                           [old[k] for k in common], "half_turn_control_error_seconds"),
                       "candidate_half_turn_control": errors([
                           number(new[k]["half_turn_control_error_seconds"]) for k in common]),
                       "candidate_half_turn_control_cycle_error": cycle_errors(
                           [new[k] for k in common], "half_turn_control_error_seconds"),
                       "paired_frozen_controls": frozen_controls})
    return result


def paired_windows(baseline: dict[str, Json], candidate: dict[str, Json]) -> list[Json]:
    """Keep passage-specific gains and failures visible at the 100 ms horizon."""
    old_rows = [row for row in rows(baseline) if row["horizon_ms"] == 100]
    new_rows = [row for row in rows(candidate) if row["horizon_ms"] == 100]
    result: list[Json] = []
    for raw_window in array(mapping(baseline["evaluation"])["windows"]):
        window = mapping(raw_window)
        index = window["window"]
        old = {int(number(row["event_sample"])): row for row in old_rows if row["window"] == index}
        new = {int(number(row["event_sample"])): row for row in new_rows if row["window"] == index}
        if old.keys() != new.keys():
            raise ValueError("paired windows have different evaluation opportunities")
        common = [k for k in old if old[k]["status"] == "predicted" and new[k]["status"] == "predicted"]
        if any(old[k]["origin_sample"] != new[k]["origin_sample"] for k in common):
            raise ValueError("paired window predictions do not share the same origin")
        pair: dict[str, Json] = {
            "window": index, "start_seconds": window["start_seconds"],
            "evaluation_start_seconds": window["calibration_end_seconds"],
            "end_seconds": window["end_seconds"], "horizon_ms": 100,
            "opportunities": len(old), "common_predictions": len(common),
            "baseline_predictions": sum(row["status"] == "predicted" for row in old.values()),
            "candidate_predictions": sum(row["status"] == "predicted" for row in new.values()),
            "sample_note": "no paired forecasts" if not common else (
                "single paired forecast; no passage-level conclusion" if len(common) == 1 else None),
        }
        for name, forecasts in (("baseline", old), ("candidate", new)):
            selected = [forecasts[k] for k in common]
            pair[name] = errors(collect_errors(selected, "error_seconds"))
            pair[name + "_cycle_error"] = cycle_errors(selected, "error_seconds")
            pair[name + "_half_turn_control"] = errors(collect_errors(selected, "half_turn_control_error_seconds"))
            pair[name + "_half_turn_control_cycle_error"] = cycle_errors(selected, "half_turn_control_error_seconds")
            frequencies = [number(row["frequency_hz"]) for row in selected]
            pair[name + "_median_origin_frequency_hz"] = statistics.median(frequencies) if frequencies else None
        result.append(pair)
    return result


def source_provenance(source: Path, binary: Path) -> dict[str, Json]:
    paths = ["runtime-core/src/cycle_bank.rs", "runtime-core/src/timebase.rs",
             "runtime-core/src/features.rs", "runtime-core/examples/cycle_clock_music_replay.rs",
             "Cargo.lock"]
    return {
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip(),
        "source_sha256": {path: sha256(source / path) for path in paths},
        "binary_sha256": sha256(binary),
        "rustc": subprocess.check_output([str(Path.home() / ".cargo/bin/rustc"), "--version"], text=True).strip(),
    }


def save_companion(report: dict[str, Json], destination: Path) -> dict[str, Json]:
    deterministic = dict(report)
    deterministic.pop("timing")
    content = (json.dumps(deterministic, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    destination.write_bytes(gzip.compress(content, mtime=0))
    return {"path": destination.name, "sha256": sha256(destination),
            "uncompressed_sha256": hashlib.sha256(content).hexdigest(), "bytes": destination.stat().st_size}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audio", "pcm", "baseline", "candidate", "baseline-source", "candidate-source",
                 "baseline-binary", "candidate-binary", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    old, new = read_json(args.baseline), read_json(args.candidate)
    for key in ("schema", "config", "feature_version", "analysis_pipeline_version",
                "native_sample_rate", "source_frames", "source_block_frames", "canonical_sample_rate",
                "canonical_hop_length", "tick_count", "protocol", "event_samples", "onset_evidence"):
        if old[key] != new[key]:
            raise ValueError(f"baseline and candidate disagree on shared input/protocol: {key}")
    if args.pcm.stat().st_size != int(number(old["source_frames"])) * 4:
        raise ValueError("decoded PCM size does not match the report source-frame count")
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
        "stream=sample_rate,channels,codec_name,duration:format=duration,size", "-of", "json", str(args.audio),
    ], text=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prefix = args.output.with_suffix("")
    artifacts = {
        "baseline": save_companion(old, prefix.with_name(prefix.name + ".baseline.json.gz")),
        "candidate": save_companion(new, prefix.with_name(prefix.name + ".candidate.json.gz")),
    }
    report = {
        "schema": "cycle-clock-music-comparison/1",
        "input": {"filename": args.audio.name, "sha256": sha256(args.audio),
                  "bytes": args.audio.stat().st_size, "ffprobe": probe,
                  "decoded_pcm_sha256": sha256(args.pcm), "decoded_pcm_bytes": args.pcm.stat().st_size,
                  "decoded_source_frames": old["source_frames"], "source_duration_seconds": old["source_duration_seconds"],
                  "decode": "ffmpeg -i INPUT -map 0:a:0 -af pan=mono|c0=0.5*c0+0.5*c1 -c:a pcm_f32le -f f32le OUTPUT",
                  "ffmpeg_version": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
                  "audio_embedded": False},
        "protocol": {**mapping(old["protocol"]),
                     "cycle_error_normalization": "error_seconds times that method's current origin frequency_hz; same current-origin units for its half-turn and frozen-calibration controls"},
        "tick_count": old["tick_count"],
        "provenance": {"baseline": source_provenance(args.baseline_source, args.baseline_binary),
                       "candidate": source_provenance(args.candidate_source, args.candidate_binary),
                       "comparison_script_sha256": sha256(Path(__file__))},
        "baseline": summarize(old), "candidate": summarize(new), "matched_onset_predictions": matched(old, new),
        "paired_windows_100ms": paired_windows(old, new),
        "artifacts": artifacts,
        "limitations": [
            "One recording; no human beat, meter, or tempo annotations.",
            "Onsets are offline local maxima of a canonical feature, not acoustic ground truth.",
            "Evaluation onset threshold sees the full song but is never fed to CycleBank or calibration; each calibration threshold uses its own 15-second prefix only.",
            "Mode IDs and calibrated reference phases are independently selected in each version; paired rows share events and origins, not identity numbers.",
            "The selected systems can choose different frequencies or subdivision levels; paired improvement does not isolate the accuracy of one unchanged physical mode.",
            "Cycle-normalized errors multiply seconds by each method's current origin frequency; that same frequency normalizes its phase-shifted and frozen-clock controls.",
            "Internal phase consistency can improve for a wrong or frozen clock; use synthetic generating-clock tests and held-out event controls too.",
            "Conditional accuracy excludes unsupported and cycle-ambiguous forecasts; all opportunities and statuses are retained.",
            "Relation stability can initially be high on short histories; counts do not establish musical polyrhythms.",
            "Elapsed runtime depends on host scheduling; timing is excluded from deterministic companion hashes.",
        ],
    }
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
