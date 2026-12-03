"""Compare supplied-MIDI bridge repeat counts against offline audio chroma.

This source-specific annotation diagnostic does not run in the runtime or training
pipeline. It does not infer a calibrated probability of a musical interpretation.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import TypeAlias, TypedDict

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize

FloatArray: TypeAlias = NDArray[np.float32] | NDArray[np.float64]
Fit: TypeAlias = tuple[float, float, float]  # loss, start, seconds per eighth
JsonValue: TypeAlias = (
    None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]
)

EXPECTED_MIDI_SHA256 = "bb77e0ae0a382aa49f5e7cebef597af0ebfd4a25eb8638f64eb13282435d7064"
EXPECTED_AUDIO_SHA256 = "8dd5e6c33a76654cfafca1fb277f8a8a0f4de64ac4171d647bd58009037e181e"
EXPECTED_REFERENCE_SCHEMA = "schism-symbolic-reference/1"
EXPECTED_FEATURE_VERSION = "reference-chroma/1"
EXPECTED_PPQ = 256
SAMPLES_PER_EIGHTH = 128  # One source MIDI tick per template sample.
CORE_START_TICK = 96256
MOTIF_TICKS = 3456
ENDING_START_TICK = 130816
ENDING_END_TICK = 134912
MOTIF_EIGHTHS = 27
ENDING_EIGHTHS = 32
START_BOUNDS = (208.0, 218.0)
EIGHTH_BOUNDS = (30 / 140, 30 / 75)
FIT_BOUNDS = [START_BOUNDS, EIGHTH_BOUNDS]
SCORE_WINDOW = (209.0, 313.0)
PERIODIC_WINDOW = (216.0, 296.0)
NEUTRAL = np.zeros(12)


class SourceMetadata(TypedDict):
    sha256: str


class Note(TypedDict):
    track: int
    on_tick: int
    off_tick: int
    pitch: int
    velocity: int


class Reference(TypedDict):
    schema: str
    source: SourceMetadata
    ticks_per_quarter: int
    notes: list[Note]


@dataclass(frozen=True)
class BridgeSource:
    core: tuple[Note, ...]
    ending: tuple[Note, ...]


@dataclass(frozen=True)
class AudioFeatures:
    time: FloatArray
    general: FloatArray
    bass: FloatArray
    source_hash: str
    version: str


def read_bridge_source(path: Path) -> BridgeSource:
    """Validate the exact source before using this recording's tick presets."""
    reference: Reference = json.loads(path.read_text())
    try:
        schema = reference["schema"]
        source_hash = reference["source"]["sha256"]
        ppq = reference["ticks_per_quarter"]
        notes = reference["notes"]
    except (KeyError, TypeError) as exc:
        raise ValueError("Reference is missing required provenance or note fields") from exc
    if schema != EXPECTED_REFERENCE_SCHEMA:
        raise ValueError(f"Unsupported MIDI reference schema: {schema!r}")
    if source_hash != EXPECTED_MIDI_SHA256:
        raise ValueError("Tick presets require the supplied tool-schism.mid source hash")
    if ppq != EXPECTED_PPQ:
        raise ValueError("Tick presets require 256 ticks per quarter")
    if not isinstance(notes, list):
        raise ValueError("Reference notes must be a list")
    try:
        for note in notes:
            fields = (
                note["track"], note["on_tick"], note["off_tick"],
                note["pitch"], note["velocity"],
            )
            if any(type(value) is not int for value in fields):
                raise ValueError("Bridge note fields must contain integers")
            if not 0 <= note["pitch"] <= 127 or not 1 <= note["velocity"] <= 127:
                raise ValueError("Bridge reference contains an invalid pitch or velocity")
            if note["off_tick"] < note["on_tick"]:
                raise ValueError("Bridge reference contains a negative note duration")
        guitar = [note for note in notes if note["track"] == 3]
        core = tuple(
            note for note in guitar
            if CORE_START_TICK <= note["on_tick"] < CORE_START_TICK + MOTIF_TICKS
        )
        ending = tuple(
            note for note in guitar
            if ENDING_START_TICK <= note["on_tick"] < ENDING_END_TICK
        )
    except (KeyError, TypeError) as exc:
        raise ValueError("Malformed note record in MIDI reference") from exc
    if len(core) != MOTIF_EIGHTHS or len(ending) != ENDING_EIGHTHS:
        raise ValueError("The selected bridge windows do not have the expected event counts")
    for selected, origin, length in (
        (core, CORE_START_TICK, MOTIF_TICKS),
        (ending, ENDING_START_TICK, ENDING_END_TICK - ENDING_START_TICK),
    ):
        offsets = [note["on_tick"] - origin for note in selected]
        if offsets != list(range(0, length, SAMPLES_PER_EIGHTH)):
            raise ValueError("Selected bridge window must have one guitar onset per eighth")
        if any(note["off_tick"] > origin + length for note in selected):
            raise ValueError("Selected bridge notes extend beyond the template window")
    return BridgeSource(core=core, ending=ending)


def read_audio_features(path: Path) -> AudioFeatures:
    with np.load(path, allow_pickle=False) as archive:
        required = ("time", "general", "bass", "source_hash", "feature_version")
        if any(key not in archive for key in required):
            raise ValueError("Audio feature archive is missing required arrays or provenance")
        time = archive["time"]
        general = archive["general"]
        bass = archive["bass"]
        source_hash = str(archive["source_hash"])
        version = str(archive["feature_version"])
    if source_hash != EXPECTED_AUDIO_SHA256:
        raise ValueError("Audio windows require the supplied recording's source hash")
    if version != EXPECTED_FEATURE_VERSION:
        raise ValueError(f"Unsupported audio feature version: {version!r}")
    if time.ndim != 1 or len(time) < 2:
        raise ValueError("Audio timestamps must be a nonempty one-dimensional sequence")
    if general.shape != bass.shape or general.shape != (len(time), 12):
        raise ValueError("Both chroma arrays must have shape (timestamps, 12)")
    if not all(np.all(np.isfinite(array)) for array in (time, general, bass)):
        raise ValueError("Audio feature arrays must be finite")
    if not np.all(np.diff(time) > 0):
        raise ValueError("Audio timestamps must be strictly increasing")
    if time[0] > SCORE_WINDOW[0] or time[-1] < SCORE_WINDOW[1]:
        raise ValueError("Audio features do not cover the complete comparison interval")
    return AudioFeatures(time, contrast(general), contrast(bass), source_hash, version)


def contrast(values: FloatArray) -> FloatArray:
    centered = values - np.mean(values, axis=-1, keepdims=True)
    return centered / np.maximum(np.linalg.norm(centered, axis=-1, keepdims=True), 1e-12)


def make_template(
    source: BridgeSource, count: int, velocity: bool, bass: bool = False
) -> NDArray[np.float64]:
    if type(count) is not int or count < 1:
        raise ValueError("Repeat count must be a positive integer")
    template = np.zeros(
        ((count * MOTIF_EIGHTHS + ENDING_EIGHTHS) * SAMPLES_PER_EIGHTH + 1, 12),
        dtype=np.float64,
    )
    for cycle in range(count):
        for note in source.core:
            if bass and note["pitch"] > 55:
                continue
            start = note["on_tick"] - CORE_START_TICK + cycle * MOTIF_TICKS
            end = note["off_tick"] - CORE_START_TICK + cycle * MOTIF_TICKS
            weight = (note["velocity"] / 127) ** .5 if velocity else 1
            template[start:end, note["pitch"] % 12] += weight
    for note in source.ending:
        if bass and note["pitch"] > 55:
            continue
        start = note["on_tick"] - ENDING_START_TICK + count * MOTIF_TICKS
        end = note["off_tick"] - ENDING_START_TICK + count * MOTIF_TICKS
        weight = (note["velocity"] / 127) ** .5 if velocity else 1
        template[start:end, note["pitch"] % 12] += weight
    template = gaussian_filter1d(template, .3 * SAMPLES_PER_EIGHTH, axis=0, mode="constant")
    template -= np.mean(template, axis=1, keepdims=True)
    norms = np.linalg.norm(template, axis=1)
    template[norms > 1e-9] /= norms[norms > 1e-9, None]
    template[norms <= 1e-9] = NEUTRAL
    return template


def eval_pred(
    time: FloatArray, start: float, eighth: float, template: FloatArray
) -> FloatArray:
    """Interpolate template directions; support is half-open at the final row."""
    if not np.isfinite(start) or not np.isfinite(eighth) or eighth <= 0:
        raise ValueError("Prediction requires a finite start and positive eighth duration")
    if time.ndim != 1 or template.ndim != 2 or template.shape[1] != 12:
        raise ValueError("Prediction requires one-dimensional times and 12-column template")
    if len(template) < 2:
        raise ValueError("Prediction needs at least two template rows")
    position = (time - start) / eighth * SAMPLES_PER_EIGHTH
    lower = np.floor(position).astype(int)
    fraction = position - lower
    clipped = np.clip(lower, 0, len(template) - 2)
    prediction = (
        template[clipped] * (1 - fraction[:, None])
        + template[clipped + 1] * fraction[:, None]
    )
    prediction[(lower < 0) | (lower >= len(template) - 1)] = NEUTRAL
    prediction /= np.maximum(np.linalg.norm(prediction, axis=1, keepdims=True), 1e-12)
    return prediction


def score(
    params: FloatArray, time: FloatArray, observations: FloatArray, template: FloatArray
) -> float:
    start, eighth = params
    prediction = eval_pred(time, float(start), float(eighth), template)
    return float(np.mean(1 - np.sum(prediction * observations, axis=1)))


def coarse_minima(
    time: FloatArray, observations: FloatArray, template: FloatArray
) -> list[Fit]:
    starts = np.arange(208.0, 218.0001, .25)
    eighths = np.arange(30 / 140, 30 / 75, .00075)
    best: list[Fit] = []
    for eighth in eighths:
        position = (time[None, :] - starts[:, None]) / eighth * SAMPLES_PER_EIGHTH
        indices = np.rint(position).astype(int)
        clipped = np.clip(indices, 0, len(template) - 1)
        prediction = template[clipped]
        prediction[(indices < 0) | (indices >= len(template))] = NEUTRAL
        costs = np.mean(1 - np.einsum("stp,tp->st", prediction, observations), axis=1)
        index = int(np.argmin(costs))
        best.append((float(costs[index]), float(starts[index]), float(eighth)))
    return sorted(best)


def refine_candidate(
    start: float, eighth: float, time: FloatArray,
    observations: FloatArray, template: FloatArray,
) -> Fit:
    initial = np.array([start, eighth])
    optimum = minimize(
        score, initial, args=(time, observations, template), method="Powell",
        bounds=FIT_BOUNDS, options={"xtol": 1e-7, "ftol": 1e-9, "maxiter": 150},
    )
    original = (score(initial, time, observations, template), start, eighth)
    refined = (float(optimum.fun), float(optimum.x[0]), float(optimum.x[1]))
    return min(refined, original)


def run_comparison(reference_path: Path, features_path: Path) -> dict[str, JsonValue]:
    source = read_bridge_source(reference_path)
    audio = read_audio_features(features_path)
    window = (audio.time >= SCORE_WINDOW[0]) & (audio.time <= SCORE_WINDOW[1])
    time, general, bass = audio.time[window], audio.general[window], audio.bass[window]
    if len(time) < 2:
        raise ValueError("No usable frames in the comparison interval")
    rows: list[JsonValue] = []
    for velocity in (False, True):
        for count in (10, 11, 12, 13):
            general_template = make_template(source, count, velocity)
            bass_template = make_template(source, count, velocity, True)
            solutions: list[Fit] = []
            for _, start, eighth in coarse_minima(time, general, general_template):
                if any(
                    abs(start - old_start) < .4 and abs(eighth - old_eighth) < .003
                    for _, old_start, old_eighth in solutions
                ):
                    continue
                solutions.append(refine_candidate(start, eighth, time, general, general_template))
                if len(solutions) >= 8:
                    break
            loss, start, eighth = min(solutions)
            params = np.array([start, eighth])
            segments: dict[str, JsonValue] = {}
            for label, lower, upper in (("core_middle", 220., 297.), ("transition", 298., 313.)):
                selected = (time >= lower) & (time <= upper)
                segments[label] = {
                    "general_cost": score(params, time[selected], general[selected], general_template),
                    "bass_cost": score(params, time[selected], bass[selected], bass_template),
                }
            row: dict[str, JsonValue] = {
                "repeat_count": count,
                "velocity_weighted": velocity,
                "fitted_start_seconds": start,
                "seconds_per_eighth": eighth,
                "quarter_bpm": 30 / eighth,
                "general_fit_cost": loss,
                "bass_check_cost": score(params, time, bass, bass_template),
                "core_end_seconds": start + count * 27 * eighth,
                "ending_end_seconds": start + (count * 27 + 32) * eighth,
                "predicted_drum_pickup_seconds": start + (count * 27 + 31) * eighth,
                "segments": segments,
                "local_basin_minima": [list(solution) for solution in sorted(solutions)],
            }
            rows.append(row)
            print(json.dumps({key: value for key, value in row.items() if key not in (
                "local_basin_minima", "segments"
            )}), flush=True)

    # The complete periodic fitting window must precede the supplied ending at
    # every allowed start and tempo, not only at the eventual optimum.
    periodic_repeats = 20
    if START_BOUNDS[0] + periodic_repeats * 27 * EIGHTH_BOUNDS[0] <= PERIODIC_WINDOW[1]:
        raise ValueError("Periodic template is too short for the declared search bounds")
    periodic: list[JsonValue] = []
    selected = (audio.time >= PERIODIC_WINDOW[0]) & (audio.time <= PERIODIC_WINDOW[1])
    periodic_time, periodic_general = audio.time[selected], audio.general[selected]
    for velocity in (False, True):
        template = make_template(source, periodic_repeats, velocity)
        solutions = [
            refine_candidate(start, eighth, periodic_time, periodic_general, template)
            for _, start, eighth in coarse_minima(periodic_time, periodic_general, template)[:10]
        ]
        loss, start, eighth = min(solutions)
        result: dict[str, JsonValue] = {
            "velocity_weighted": velocity,
            "start_phase_seconds": start,
            "seconds_per_eighth": eighth,
            "quarter_bpm": 30 / eighth,
            "period_seconds": 27 * eighth,
            "general_cost": loss,
            "window_seconds": list(PERIODIC_WINDOW),
        }
        periodic.append(result)
        print("periodic", result, flush=True)

    return {
        "schema": "schism-bridge-repeat-comparison/1",
        "source_reference_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        "feature_file_sha256": hashlib.sha256(features_path.read_bytes()).hexdigest(),
        "feature_source_sha256": audio.source_hash,
        "feature_version": audio.version,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "config": {
            "fixed_scoring_window": list(SCORE_WINDOW),
            "start_bounds_seconds": list(START_BOUNDS),
            "quarter_bpm_bounds": [75, 140],
            "template": "guitar track 3, repeated first 27-eighth motif then original 32-eighth ending",
            "feature_transform": "subtract framewise pitch-class mean and L2 normalize observed and template chroma",
            "outside_support_template": "zero contrast; no directional pitch-class prediction",
            "smoothing_sigma_eighths": .3,
            "fit_feature": "general chroma",
            "check_feature": "bass-range chroma, not statistically independent of general",
            "loss": "mean 1-dot of normalized chroma contrasts; no-support prediction zero",
            "grid_start_step": .25,
            "grid_eighth_step": .00075,
            "refinement": "best 8 separated basins / Powell",
            "failed_initial_objective": (
                "Uncentered cosine with uniform chroma background favored shortening the modeled phrase; "
                "preserved separately as bridge-repeat-raw-chroma-failed.json. "
                "This diagnostic revision was made after inspecting that failure."
            ),
            "timing_anchor_used_in_fit": False,
            "score_PDF_used_in_fit": False,
        },
        "models": rows,
        "boundary_free_periodic_fit": periodic,
        "limitations": [
            "Retrospective offline supplied-template comparison, not a causal detector.",
            "Bass check comes from a different frequency range of the same recording, not an independent recording.",
            "The model assumes constant tempo through the bridge and one fixed MIDI voicing; local recording deviations can dominate residuals.",
            "Model loss differences are not calibrated evidence probabilities.",
            "Start and support boundaries are uncertain and repeated-phrase aliases remain possible.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("features", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run_comparison(args.reference, args.features)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
