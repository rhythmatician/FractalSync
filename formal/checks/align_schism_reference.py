#!/usr/bin/env python3
"""Offline symbolic/audio correspondence diagnostic, never a runtime feature.

The supplied MIDI is a transcription, not a performance clock. This script
retains several global alignments and their disagreement, and summarizes only
local affine windows. Spread is a sensitivity diagnostic, not a confidence
interval. The audio features below label the evaluation reference only; they
are never supplied to CycleBank, a predictor, or a training pipeline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
from scipy import ndimage, optimize, signal


STEP = 0.1
SCHISM_MIDI_SHA256 = "bb77e0ae0a382aa49f5e7cebef597af0ebfd4a25eb8638f64eb13282435d7064"
SCHISM_AUDIO_SHA256 = "8dd5e6c33a76654cfafca1fb277f8a8a0f4de64ac4171d647bd58009037e181e"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized(rows: np.ndarray) -> np.ndarray:
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)


def decode(source: Path, sample_rate: int = 22050) -> np.ndarray:
    """Diagnostic mono decode. Canonical native telemetry is read separately."""
    return np.frombuffer(subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(source), "-map", "0:a:0",
        "-af", "pan=mono|c0=0.5*c0+0.5*c1", "-ar", str(sample_rate),
        "-f", "f32le", "-c:a", "pcm_f32le", "-",
    ]), dtype="<f4")


def audio_features(source: Path, cache: Path) -> dict[str, np.ndarray]:
    source_hash = sha256(source)
    script_hash = sha256(Path(__file__))
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if (str(saved["source_hash"]) == source_hash and
                    str(saved["feature_version"]) == "reference-chroma/1" and
                    str(saved["feature_script_hash"]) == script_hash):
                return {key: saved[key] for key in saved.files}
    rate = 22050
    audio = decode(source, rate)
    frequencies, times, spectrum = signal.stft(
        audio, fs=rate, nperseg=8192, noverlap=8192-1103,
        boundary="zeros", padded=True,
    )
    magnitude = np.abs(spectrum)
    notes = np.arange(24, 84)
    salience = np.zeros((len(notes), len(times)), dtype=np.float32)
    for index, note in enumerate(notes):
        center = 440 * 2 ** ((note-69)/12)
        mask = (frequencies >= center*2**(-.48/12)-rate/8192*.4) & (frequencies <= center*2**(.48/12)+rate/8192*.4)
        salience[index] = np.max(magnitude[mask], axis=0)
    grid = np.arange(0, len(audio)/rate+STEP/2, STEP)

    def chroma(low: int, high: int) -> np.ndarray:
        values = np.zeros((12, len(times)), dtype=np.float32)
        for index, note in enumerate(notes):
            if low <= note <= high:
                values[note % 12] += salience[index]
        values = ndimage.gaussian_filter1d(np.sqrt(values), 1.0, axis=1)
        return normalized(np.stack([np.interp(grid, times, row) for row in values], axis=1)).astype(np.float32)

    # Separate short-window spectral novelty is reserved for local checking.
    f2, t2, z2 = signal.stft(audio, fs=rate, nperseg=2048, noverlap=2048-220,
                            boundary="zeros", padded=True)
    mag2 = np.sqrt(np.abs(z2))
    difference = np.maximum(0, np.diff(mag2, axis=1, prepend=mag2[:, :1]))
    bands = [(35, 180), (180, 500), (500, 2000), (2000, 6000), (6000, 10000)]
    novelty = np.stack([difference[(f2 >= lo) & (f2 < hi)].mean(axis=0) for lo, hi in bands])
    novelty = ndimage.gaussian_filter1d(novelty, 1.2, axis=1)
    # Remove a local floor and scale each band. This is an offline diagnostic.
    novelty = np.maximum(0, novelty-ndimage.median_filter(novelty, size=(1, 101)))
    novelty /= np.maximum(np.quantile(novelty, .95, axis=1, keepdims=True), 1e-9)
    result = {
        "source_hash": np.array(source_hash), "feature_version": np.array("reference-chroma/1"),
        "feature_script_hash": np.array(script_hash), "audio_duration": np.array(len(audio)/rate),
        "time": grid, "general": chroma(36, 83), "bass": chroma(24, 55),
        "bass_original": chroma(28, 55), "novelty_time": t2,
        "novelty": novelty.astype(np.float32),
    }
    np.savez_compressed(cache, **result)
    return result


def midi_features(reference: dict) -> dict[str, np.ndarray]:
    grid = np.arange(0, reference["duration_seconds"]+STEP/2, STEP)
    by_track = {t["index"]: t["name"] for t in reference["tracks"]}

    def chroma(names: set[str], attack: bool = False) -> np.ndarray:
        values = np.zeros((len(grid), 12), dtype=np.float64)
        for note in reference["notes"]:
            if by_track[note["track"]] not in names or note["off_seconds"] is None:
                continue
            left = np.searchsorted(grid, note["on_seconds"])
            right = max(left+1, np.searchsorted(grid, note["off_seconds"]))
            weight = np.exp(-(grid[left:right]-note["on_seconds"])/.25) if attack else 1.0
            values[left:right, note["pitch"] % 12] += weight
        values = ndimage.gaussian_filter1d(values, .6, axis=0)
        return normalized(values).astype(np.float32)

    return {"time": grid, "general": chroma({"Guitar", "Electric guitar", "Bass guitar"}),
            "bass": chroma({"Bass guitar"}),
            "attack": chroma({"Guitar", "Electric guitar", "Bass guitar"}, attack=True)}


def monotone_path(cost: np.ndarray, penalty: float, free_audio_tail: int = 40) -> tuple[np.ndarray, float]:
    """DTW (1,1),(1,0),(0,1), fixed start, optional <=4 s unused audio tail.

    A row-wise prefix minimum computes the same recurrence as the scalar
    implementation used in the tests. The endpoint is scored per path length
    only after backtracking; optimization uses accumulated cost plus an unused
    tail charge, so candidates with different endpoints aren't free truncations.
    """
    n, m = cost.shape
    previous = np.full(m+1, np.inf)
    previous[0] = 0.0
    directions = np.zeros((n, m), dtype=np.uint8)
    for i in range(n):
        diagonal = previous[:-1]
        vertical = previous[1:]+penalty
        direct = cost[i]+np.minimum(diagonal, vertical)
        cumulative = np.cumsum(cost[i].astype(np.float64)+penalty, dtype=np.float64)
        current = cumulative+np.minimum.accumulate(direct-cumulative)
        left = np.r_[np.inf, current[:-1]+penalty]+cost[i]
        directions[i] = np.where(direct <= left+1e-10, np.where(diagonal <= vertical, 0, 1), 2)
        previous = np.r_[np.inf, current]
    first_end = max(1, m-free_audio_tail)
    tail_cost = .15*np.arange(m-first_end, -1, -1)
    j = first_end+int(np.argmin(previous[first_end:]+tail_cost))
    value = float(previous[j])
    i = n
    path = []
    while i > 0 and j > 0:
        path.append((i-1, j-1))
        direction = directions[i-1, j-1]
        if direction != 2:
            i -= 1
        if direction != 1:
            j -= 1
    if i or j:
        raise ValueError("DTW backtrack failed to reach origin")
    return np.array(path[::-1], dtype=np.int32), value


def align_variant(midi: dict[str, np.ndarray], acoustic: dict[str, np.ndarray],
                  name: str, bass_weight: float, penalty: float,
                  attacks: bool = False, original_bass: bool = False,
                  fixed_end: bool = False) -> dict:
    general = midi["attack" if attacks else "general"]
    cost = 1-general @ acoustic["general"].T
    bass_active = np.linalg.norm(midi["bass"], axis=1) > .1
    bass_cost = 1-midi["bass"] @ acoustic["bass_original" if original_bass else "bass"].T
    cost[bass_active] = (1-bass_weight)*cost[bass_active]+bass_weight*bass_cost[bass_active]
    cost = np.maximum(cost, 0)
    path, total = monotone_path(cost, penalty, 0 if fixed_end else 40)
    mapped = np.zeros(len(midi["time"]))
    for index in range(len(mapped)):
        mapped[index] = np.median(acoustic["time"][path[path[:, 0] == index, 1]])
    return {"name": name, "bass_weight": bass_weight, "gap_penalty": penalty,
            "attacks": attacks, "original_bass_range": original_bass, "fixed_end": fixed_end,
            "accumulated_cost": total, "mean_path_cosine_cost": float(np.mean(cost[path[:, 0], path[:, 1]])),
            "path_length": len(path), "audio_end_seconds": float(acoustic["time"][path[-1, 1]]),
            "map_audio_seconds": mapped.tolist()}


def affine_fit(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    center = float(np.mean(x))
    slope, intercept = np.polyfit(x-center, y, 1)
    fit = optimize.least_squares(lambda p: p[0]+p[1]*(x-center)-y,
                                [intercept, slope], loss="soft_l1", f_scale=.15)
    residual = y-(fit.x[0]+fit.x[1]*(x-center))
    return {"midi_center": center, "audio_center": float(fit.x[0]), "slope": float(fit.x[1]),
            "residual_median_abs_seconds": float(np.median(np.abs(residual))),
            "residual_p95_abs_seconds": float(np.quantile(np.abs(residual), .95))}


def local_summaries(midi: dict[str, np.ndarray], variants: list[dict], windows: list[dict]) -> list[dict]:
    times = midi["time"]
    maps = np.array([v["map_audio_seconds"] for v in variants])
    summaries = []
    for window in windows:
        lo, hi = window["midi_start"], window["midi_end"]
        use = (times >= lo+.3) & (times <= hi-.3)
        fits = [affine_fit(times[use], values[use]) for values in maps]
        central = affine_fit(times[use], np.median(maps[:, use], axis=0))
        starts = [fit["audio_center"]+fit["slope"]*(lo-fit["midi_center"]) for fit in fits]
        ends = [fit["audio_center"]+fit["slope"]*(hi-fit["midi_center"]) for fit in fits]
        summaries.append({**window, "variant_fits": fits, "central_fit": central,
                          "audio_start_candidates": starts, "audio_end_candidates": ends,
                          "mapping_spread_median_seconds": float(np.median(np.ptp(maps[:, use], axis=0))),
                          "mapping_spread_p95_seconds": float(np.quantile(np.ptp(maps[:, use], axis=0), .95)),
                          "slope_min": min(f["slope"] for f in fits),
                          "slope_max": max(f["slope"] for f in fits)})
    return summaries


def tick_seconds(reference: dict, tick: int) -> float:
    segment = next(s for s in reversed(reference["tempo_segments"]) if s["tick"] <= tick)
    return segment["seconds"]+(tick-segment["tick"])*segment["microseconds_per_quarter"]/reference["ticks_per_quarter"]/1e6


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    reference = json.loads(args.reference.read_text())
    if reference["source"]["sha256"] != SCHISM_MIDI_SHA256 or sha256(args.audio) != SCHISM_AUDIO_SHA256:
        raise ValueError("The selected passage presets require the audited Schism MIDI and recording")
    acoustic = audio_features(args.audio, args.output/"audio-reference-features.npz")
    symbolic = midi_features(reference)
    configurations = [
        ("original_like", .35, .18, False, True, True),
        ("original_free", .35, .18, False, True, False),
        ("bass_fixed", .65, .18, False, False, True),
        ("bass_free", .65, .18, False, False, False),
        ("chroma_fixed", 0., .18, False, False, True),
        ("chroma_free", 0., .18, False, False, False),
        ("attack_fixed", .35, .30, True, False, True),
        ("attack_free", .35, .30, True, False, False),
    ]
    variants = []
    for name, weight, penalty, attack, original, fixed in configurations:
        variant = align_variant(symbolic, acoustic, name, weight, penalty, attack, original, fixed)
        variants.append(variant)
        print(name, "mean cosine cost", variant["mean_path_cosine_cost"], flush=True)
    windows = [
        {"label": "opening_riff", "midi_start": tick_seconds(reference, 11392), "midi_end": tick_seconds(reference, 17664)},
        {"label": "pre_bridge", "midi_start": 180., "midi_end": 205.},
        {"label": "bridge_entry", "midi_start": 205., "midi_end": 230.},
        {"label": "bridge_middle", "midi_start": 235., "midi_end": 275.},
        {"label": "bridge_exit", "midi_start": 280., "midi_end": 300.},
        {"label": "final_verse", "midi_start": tick_seconds(reference, 157312), "midi_end": tick_seconds(reference, 169600)},
        {"label": "outro", "midi_start": tick_seconds(reference, 169600), "midi_end": tick_seconds(reference, 173696)},
        {"label": "heavy_outro", "midi_start": tick_seconds(reference, 173696), "midi_end": tick_seconds(reference, 177664)},
    ]
    matrix = np.array([v["map_audio_seconds"] for v in variants])
    result = {"schema": "schism-reference-alignment/1", "offline": True,
              "method": "four feature configurations crossed with two endpoint policies; global paths are candidate correspondences, no posterior or absolute correspondence guarantee; medians across aliases are diagnostic only",
              "source_audio_sha256": sha256(args.audio), "source_midi_sha256": reference["source"]["sha256"],
              "reference_sha256": sha256(args.reference), "script_sha256": sha256(Path(__file__)),
              "python": platform.python_version(), "numpy": np.__version__,
              "frame_seconds": STEP, "audio_duration_seconds": float(acoustic["audio_duration"]),
              "midi_seconds": symbolic["time"].tolist(), "variants": variants,
              "median_audio_seconds": np.median(matrix, axis=0).tolist(),
              "mapping_spread_seconds": np.ptp(matrix, axis=0).tolist(),
              "windows": local_summaries(symbolic, variants, windows)}
    (args.output/"alignment-candidates.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    for window in result["windows"]:
        print(window["label"], window["central_fit"], "spread", window["mapping_spread_p95_seconds"], flush=True)


if __name__ == "__main__":
    main()
