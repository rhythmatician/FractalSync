"""Offline reference-rate diagnostics on an unchanged native CycleBank trace.

Reference intervals come from a separate score/MIDI and acoustic rate audit.
This script neither changes native modes nor selects a production clock. Rate
proximity is not beat accuracy, causal coupling, or a meter identification.
The affine reference and any same-ID phase summaries are retrospective.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class Role:
    name: str
    cycles_per_quarter: float


@dataclass(frozen=True)
class ReferenceInterval:
    label: str
    audio_start: float
    audio_end: float
    quarter_rate_hz: float
    quarter_phase_at_start: float
    source_status: str
    rate_uncertainty_fraction: float
    roles: tuple[Role, ...]

    def __post_init__(self) -> None:
        numbers = (self.audio_start, self.audio_end, self.quarter_rate_hz,
                   self.quarter_phase_at_start, self.rate_uncertainty_fraction)
        if not all(math.isfinite(x) for x in numbers):
            raise ValueError("nonfinite reference interval")
        if self.audio_start < 0 or self.audio_end <= self.audio_start:
            raise ValueError("reference interval must have positive duration")
        if self.quarter_rate_hz <= 0 or not 0 <= self.rate_uncertainty_fraction < 1:
            raise ValueError("invalid reference rate or sensitivity range")
        if not self.roles or len({r.name for r in self.roles}) != len(self.roles):
            raise ValueError("roles must have unique nonempty names")
        if any(not r.name or not math.isfinite(r.cycles_per_quarter) or
               r.cycles_per_quarter <= 0 for r in self.roles):
            raise ValueError("invalid reference role")


@dataclass(frozen=True)
class Observation:
    identity: tuple[int, ...]
    frequency_hz: float
    phase_turns: float
    support: str


@dataclass(frozen=True)
class Frame:
    sample: int
    epoch: int
    observations: tuple[Observation, ...]


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_intervals(path: Path) -> tuple[ReferenceInterval, ...]:
    data = json.loads(path.read_text())
    intervals = []
    for row in data["evaluation_intervals"]:
        intervals.append(ReferenceInterval(
            label=str(row["label"]), audio_start=float(row["audio_start"]),
            audio_end=float(row["audio_end"]),
            quarter_rate_hz=float(row["quarter_rate_hz"]),
            quarter_phase_at_start=float(row["quarter_phase_at_start"]),
            source_status=str(row["source_status"]),
            rate_uncertainty_fraction=float(row["rate_uncertainty_fraction"]),
            roles=tuple(Role(str(r["name"]), float(r["cycles_per_quarter"]))
                        for r in row["roles"])))
    if not intervals:
        raise ValueError("no explicitly supplied evaluation intervals")
    return tuple(intervals)


def read_trace(path: Path) -> tuple[dict, list[list]]:
    with gzip.open(path, "rt") as stream:
        header = json.loads(next(stream))
        if header["schema"] != "fullrate-cycle-clock/1":
            raise ValueError("unsupported native trace schema")
        rows = [json.loads(line) for line in stream]
    footer = rows.pop()
    expected = ["id", "frequencyHz", "phase", "confidence", "missingObservations",
                "frequencySlope", "frequencyUncertainty", "strength",
                "channelSupport", "age"]
    if header["mode_columns"] != expected:
        raise ValueError("native mode column order changed")
    if (header["canonical_sample_rate"] != 48000 or
            header["canonical_hop_length"] != 1024):
        raise ValueError("unexpected native timebase")
    if not rows or footer["tick_count"] != len(rows) or footer["last_sample"] != rows[-1][0]:
        raise ValueError("incomplete native trace")
    if any(b[0] - a[0] != 1024 for a, b in zip(rows, rows[1:])):
        raise ValueError("nonuniform native trace")
    return header, rows


def native_frames(rows: Sequence[list], previous_eligibility: bool) -> list[Frame]:
    frames = []
    for row in rows:
        observations = []
        for mode in row[3]:
            if mode[4] != 0 or mode[3] < 0.15:
                continue
            frequency = float(mode[1])
            if previous_eligibility and not 0.5 <= frequency <= 6.0:
                continue
            observations.append(Observation((int(mode[0]),), frequency,
                                            float(mode[2]) / (2 * math.pi), "direct"))
        frames.append(Frame(int(row[0]), int(row[1]), tuple(observations)))
    return frames


def persistent_pools(rows: Sequence[list], with_gates: bool = False,
                     archive_directory: Path | None = None) -> tuple[dict[str, list[Frame]], dict]:
    # Existing offline tracker, unchanged. Its evidence and covariance are not
    # reconstructed from the reference. No score or alignment enters this call.
    from persistent_common_clock import Clock, build_tracks
    tracks, _ = build_tracks(rows, "persistent")

    def convert(clock_rows: list[list[Clock]]) -> list[Frame]:
        return [Frame(int(row[0]), int(row[1]), tuple(
            Observation((int(clock.uid),), float(clock.rate), float(clock.phase), clock.support)
            for clock in clocks)) for row, clocks in zip(rows, clock_rows)]

    pools = {"persistent_common": convert(tracks)}
    replay = {}
    if with_gates:
        from competing_clock_models import Config, validate_tracks
        reference = Config()
        variants = {"reference": reference,
                    "colored_likelihood_only": replace(reference, sigma_turns=0.08,
                        correlation_seconds=0.30, require_equivalence=False)}
        for name, config in variants.items():
            gated, summary, _ = validate_tracks(rows, tracks, config)
            pools[name + "_gate"] = convert(gated)
            verification = None
            if archive_directory is not None:
                evidence_path = archive_directory / (name + "-evidence.jsonl.gz")
                compared = 0
                with gzip.open(evidence_path, "rt") as stream:
                    for index, line in enumerate(stream):
                        if index >= len(rows):
                            raise ValueError("archived gate evidence contains extra ticks")
                        archived = json.loads(line)
                        if archived[0] != rows[index][0]:
                            raise ValueError("archived gate evidence timestamp differs")
                        if sorted(archived[3]) != sorted(c.uid for c in gated[index]):
                            raise ValueError("new gate replay differs from archived accepted IDs")
                        allowed = {tuple(key) for key in archived[2]}
                        if any(c.key not in allowed for c in gated[index]):
                            raise ValueError("archived gate ratio differs from replay")
                        compared += 1
                if compared != len(rows):
                    raise ValueError("archived gate evidence is incomplete")
                verification = {"evidence_sha256": sha256(evidence_path),
                    "compared_ticks": compared, "accepted_ids_match_every_tick": True}
            replay[name] = {"summary": summary, "archive_verification": verification}
    return pools, replay


def longest_true_run(values: Sequence[bool]) -> int:
    current = longest = 0
    for value in values:
        current = current + 1 if value else 0
        longest = max(longest, current)
    return longest


def _frequency_matrix(frames: Sequence[Frame]) -> np.ndarray:
    width = max((len(frame.observations) for frame in frames), default=0)
    matrix = np.full((len(frames), max(1, width)), np.nan)
    for i, frame in enumerate(frames):
        matrix[i, :len(frame.observations)] = [o.frequency_hz for o in frame.observations]
    return matrix


def coverage(matrix: np.ndarray, target: float, tolerance: float) -> np.ndarray:
    return np.any(np.abs(matrix / target - 1.0) <= tolerance, axis=1)


def same_identity_runs(frames: Sequence[Frame], hop: int = 1024) -> list[list[tuple[Frame, Observation]]]:
    """Contiguous direct observations only; gaps, epochs, and IDs split runs."""
    active: dict[tuple[int, ...], list[tuple[Frame, Observation]]] = {}
    complete: list[list[tuple[Frame, Observation]]] = []
    previous: Frame | None = None
    for frame in frames:
        if previous is not None and (frame.epoch != previous.epoch or frame.sample != previous.sample + hop):
            complete.extend(active.values())
            active = {}
        current = {o.identity: o for o in frame.observations if o.support == "direct"}
        for identity in list(active):
            if identity not in current:
                complete.append(active.pop(identity))
        for identity, observation in current.items():
            active.setdefault(identity, []).append((frame, observation))
        previous = frame
    complete.extend(active.values())
    return complete


def phase_diagnostics(frames: Sequence[Frame], interval: ReferenceInterval,
                      role: Role, sample_rate: int, hop: int) -> dict:
    """Gauge-invariant retrospective diagnostics, not downbeat estimation."""
    target = interval.quarter_rate_hz * role.cycles_per_quarter
    records = []
    rejected_innovation = 0
    for run in same_identity_runs(frames, hop):
        times = np.array([f.sample / sample_rate for f, _ in run])
        if len(times) < 2:
            continue
        span = float(times[-1] - times[0])
        if span < 2.0 or span * target < 1.0:
            continue
        frequencies = np.array([o.frequency_hz for _, o in run])
        matched = np.mean(np.abs(frequencies / target - 1.0) <= 0.05)
        if matched < 0.8:
            continue
        phase = np.array([o.phase_turns for _, o in run])
        delta = (np.diff(phase) + 0.5) % 1.0 - 0.5
        predicted_delta = 0.5 * (frequencies[1:] + frequencies[:-1]) * np.diff(times)
        innovations = delta - predicted_delta
        if np.max(np.abs(innovations)) > 0.22:
            rejected_innovation += 1
            continue
        unwrapped = np.r_[phase[0], phase[0] + np.cumsum(delta)]
        reference = role.cycles_per_quarter * (interval.quarter_phase_at_start +
                    interval.quarter_rate_hz * (times - interval.audio_start))
        residual = unwrapped - reference
        centered = residual - np.mean(residual)
        records.append({
            "identity": list(run[0][1].identity), "start_seconds": float(times[0]),
            "end_seconds": float(times[-1]), "span_seconds": span, "samples": len(run),
            "frequency_matched_fraction_5pct": float(matched),
            "circular_concentration": float(abs(np.mean(np.exp(2j * np.pi * residual)))),
            "phase_residual_rms_turns_after_constant_offset": float(np.sqrt(np.mean(centered**2))),
            "net_phase_residual_change_turns": float(residual[-1] - residual[0]),
            "max_unwrap_innovation_turns": float(np.max(np.abs(innovations))),
        })
    return {
        "method": "same native ID, direct consecutive ticks; >=2s and >=1 reference cycle; >=80% rate hits within5%; unwrap innovation<=0.22turn; unknown constant phase removed",
        "usable_runs": len(records), "rejected_unwrap_runs": rejected_innovation,
        "sum_run_spans_seconds": sum(r["span_seconds"] for r in records),
        "note": "Concurrent runs overlap; total run span is not song-time coverage. The affine reference and branch heuristic limit phase interpretation. Constant offset fit is retrospective and does not identify the beat/downbeat origin.",
        "runs": records,
    }


def evaluate_pool(frames: Sequence[Frame], interval: ReferenceInterval,
                  sample_rate: int, hop: int, rng_seed: int = 343) -> dict:
    selected = [frame for frame in frames
                if interval.audio_start <= frame.sample / sample_rate < interval.audio_end]
    if not selected:
        raise ValueError(f"interval {interval.label!r} has no trace ticks")
    matrix = _frequency_matrix(selected)
    dt = hop / sample_rate
    result = {"ticks": len(selected),
              "ticks_with_any_observation": int(np.sum(np.any(np.isfinite(matrix), axis=1))),
              "observation_count": int(np.sum(np.isfinite(matrix))), "roles": {}}
    # Fixed random-rate controls describe accidental frequency coverage of this
    # candidate pool. They are not an exchangeable null or significance test.
    random_rates = np.exp(np.random.default_rng(rng_seed).uniform(math.log(0.0625), math.log(8.0), 128))
    random_baselines = {}
    for tolerance in (0.02, 0.05):
        fractions = [float(np.mean(coverage(matrix, rate, tolerance))) for rate in random_rates]
        random_baselines[str(tolerance)] = {"median": float(np.median(fractions)),
            "p95": float(np.quantile(fractions, 0.95)), "mean": float(np.mean(fractions)),
            "min": min(fractions), "max": max(fractions)}
    result["fixed_random_target_control"] = {
        "seed": rng_seed, "n": 128, "distribution": "log-uniform0.0625–8Hz; each sampled target held fixed throughout interval",
        "coverage_by_tolerance": random_baselines,
        "interpretation": "Sensitivity diagnostic only; not a calibrated null distribution or p-value."}
    for role in interval.roles:
        target = interval.quarter_rate_hz * role.cycles_per_quarter
        role_result = {"cycles_per_quarter": role.cycles_per_quarter,
                       "target_hz": target,
                       "inside_native_default_frequency_range": 0.0625 <= target <= 8.0,
                       "inside_previous_single_eligibility_range": 0.5 <= target <= 6.0,
                       "coverage": {}}
        for tolerance in (0.02, 0.05):
            hit = coverage(matrix, target, tolerance)
            low = target * (1 - interval.rate_uncertainty_fraction)
            high = target * (1 + interval.rate_uncertainty_fraction)
            guaranteed = np.any((matrix >= (1 - tolerance) * high) &
                                (matrix <= (1 + tolerance) * low), axis=1)
            possible = np.any((matrix >= (1 - tolerance) * low) &
                             (matrix <= (1 + tolerance) * high), axis=1)
            # The same identity, not a new closest candidate at each tick.
            longest_identity = 0
            active: dict[tuple[int, ...], int] = {}
            previous: Frame | None = None
            for frame in selected:
                if previous is not None and (frame.epoch != previous.epoch or frame.sample != previous.sample + hop):
                    active = {}
                active = {o.identity: active.get(o.identity, 0) + 1
                          for o in frame.observations
                          if abs(o.frequency_hz / target - 1) <= tolerance}
                longest_identity = max(longest_identity, max(active.values(), default=0))
                previous = frame
            off_targets = {str(multiplier): float(np.mean(coverage(matrix, target * multiplier, tolerance)))
                           for multiplier in (0.8, 0.9, 1.1, 1.2)}
            role_result["coverage"][str(tolerance)] = {
                "matching_ticks": int(np.sum(hit)), "fraction": float(np.mean(hit)),
                "longest_any_identity_run_seconds": longest_true_run(hit) * dt,
                "longest_same_identity_run_seconds": longest_identity * dt,
                "reference_rate_sensitivity": {
                    "fractional_half_width": interval.rate_uncertainty_fraction,
                    "ticks_with_one_mode_matching_entire_rate_range": int(np.sum(guaranteed)),
                    "ticks_with_a_mode_matching_some_rate_in_range": int(np.sum(possible)),
                    "interpretation": "Declared sensitivity range, not a calibrated confidence interval."},
                "off_target_multiplier_coverage": off_targets,
            }
        role_result["phase_diagnostics"] = phase_diagnostics(selected, interval, role, sample_rate, hop)
        result["roles"][role.name] = role_result
    return result


def evaluate(trace: Path, reference: Path, include_persistent: bool = True,
             competing_gates: bool = False, gate_archive_directory: Path | None = None) -> dict:
    header, rows = read_trace(trace)
    reference_data = json.loads(reference.read_text())
    if reference_data.get("source_audio_sha256") != header["source_sha256"]:
        raise ValueError("reference audio hash is missing or differs from native trace")
    intervals = read_intervals(reference)
    pools = {"native_direct": native_frames(rows, False),
             "previous_single_eligibility": native_frames(rows, True)}
    gate_replay = {}
    if competing_gates and not include_persistent:
        raise ValueError("competing gates require the unchanged persistent tracker")
    if gate_archive_directory is not None and not competing_gates:
        raise ValueError("archive verification requires competing-gate replay")
    if include_persistent:
        persistent, gate_replay = persistent_pools(rows, competing_gates, gate_archive_directory)
        pools.update(persistent)
    outputs = []
    for interval in intervals:
        outputs.append({"label": interval.label, "audio_start": interval.audio_start,
            "audio_end": interval.audio_end, "quarter_rate_hz": interval.quarter_rate_hz,
            "quarter_phase_at_start": interval.quarter_phase_at_start,
            "rate_uncertainty_fraction": interval.rate_uncertainty_fraction,
            "source_status": interval.source_status,
            "pools": {name: evaluate_pool(frames, interval, header["canonical_sample_rate"],
                         header["canonical_hop_length"]) for name, frames in pools.items()}})
    return {"schema": "schism-reference-clock-diagnostics/1", "trace_sha256": sha256(trace),
            "reference_sha256": sha256(reference), "source_audio_sha256": header["source_sha256"],
            "script_sha256": sha256(Path(__file__)), "trace_ticks": len(rows),
            "competing_gate_replay": gate_replay,
            "native_default_frequency_range_hz": [0.0625, 8.0],
            "prior_single_eligibility_frequency_range_hz": [0.5, 6.0],
            "native_frequency_bounds_source": "runtime-core/src/cycle_bank.rs CycleBankConfig::default at f135f9fcd261122354e3e29031fb9e92916a5446",
            "pool_definitions": {
                "native_direct": "Current directly observed native modes, confidence>=0.15; no extra frequency truncation.",
                "previous_single_eligibility": "Same native modes with previous research cut0.5<=f<=6Hz.",
                "persistent_common": "Unchanged earlier persistent_common_clock.Tracker outputs; includes strict/soft/coast support, never uses reference. No direct native-ID phase diagnostic for these derived outputs.",
                "reference_gate": "Unchanged competing_clock_models.Config reference gate intersected with same persistent clocks; no score or reference rate enters either estimator.",
                "colored_likelihood_only_gate": "Unchanged colored likelihood-only ablation (sigma0.08turn,OU0.30s,no equivalence), intersected with same persistent clocks. This gate accepted detuned controls in the preceding experiment."},
            "limitations": [
                "Reference-rate coverage is a retrospective upper bound from any available candidate, not online selection accuracy.",
                "No hierarchy or musical role is supplied to CycleBank or the persistent tracker.",
                "Frequency coincidence does not establish a common clock, meter, additive grouping, or causal coupling.",
                "Off-target and random frequency controls measure candidate-pool coverage; those frequencies can carry other genuine musical structure and are not known false clocks.",
                "Native phase origins are arbitrary; phase summaries remove a fitted constant and do not claim beat/downbeat timing.",
                "Reference uncertainty is a declared rate-estimation sensitivity range, not a calibrated probability.",
                "This song was used to develop the experiment; it is not independent generalization evidence."],
            "evaluation_intervals": outputs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--without-persistent", action="store_true")
    parser.add_argument("--competing-gates", action="store_true",
                        help="Rerun the two unchanged earlier competing-model gates")
    parser.add_argument("--gate-archive-directory", type=Path,
                        help="Additionally verify every accepted UID against earlier saved gate evidence")
    args = parser.parse_args()
    result = evaluate(args.trace, args.reference, not args.without_persistent,
                      args.competing_gates, args.gate_archive_directory)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
