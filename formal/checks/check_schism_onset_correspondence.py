#!/usr/bin/env python3
"""Local affine MIDI/transient correspondence, with explicit competing peaks.

This source-specific offline reference check supplies MIDI note roles and
search windows. It is neither blind beat tracking nor a calibrated alignment
posterior. Repeated grooves can give several equally plausible offsets.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from align_schism_reference import SCHISM_AUDIO_SHA256, SCHISM_MIDI_SHA256, sha256, tick_seconds


def affine_scores(event_times: np.ndarray, weights: np.ndarray, times: np.ndarray,
                  evidence: np.ndarray, starts: np.ndarray, slopes: np.ndarray) -> np.ndarray:
    result = np.empty((len(slopes), len(starts)))
    for i, slope in enumerate(slopes):
        values = np.interp(starts[:, None]+slope*event_times[None, :], times, evidence,
                           left=0.0, right=0.0)
        result[i] = values @ weights
    return result


def search(reference: dict, acoustic: dict[str, np.ndarray], window: dict, part: str) -> dict:
    mlo, mhi = window["midi_start"], window["midi_end"]
    times, novelty = acoustic["novelty_time"], acoustic["novelty"]
    notes = [n for n in reference["notes"] if n["track"] == 1 and mlo <= n["on_seconds"] < mhi]
    # Explicit hypotheses for this supplied percussion track. No drum voices
    # or spectral band assignments are inferred by the native estimator.
    groups = [([40,38], (novelty[2]+novelty[3])/2),
              ([41,43,45,47,50], (novelty[1]+novelty[2])/2),
              ([42,51,52,55,57], novelty[4])]
    starts = np.arange(window["audio_start_min"], window["audio_start_max"], .01)
    slopes = np.arange(.90, 1.081, .001)
    scores = np.zeros((len(slopes), len(starts)))
    group_counts = []
    for pitches, evidence in groups:
        selected = [n for n in notes if n["pitch"] in pitches]
        if part == "first":
            selected = [n for n in selected if n["on_seconds"] < (mlo+mhi)/2]
        elif part == "second":
            selected = [n for n in selected if n["on_seconds"] >= (mlo+mhi)/2]
        elif part != "all":
            raise ValueError("unknown window partition")
        group_counts.append({"pitches": pitches, "count": len(selected)})
        if not selected:
            continue
        event_times = np.array([n["on_seconds"]-mlo for n in selected])
        weights = np.array([n["velocity"] for n in selected], dtype=float)
        weights /= weights.sum()
        evidence = ((evidence-ndimage.gaussian_filter1d(evidence, 100)) /
                    (np.sqrt(ndimage.gaussian_filter1d(evidence**2, 100))+.1))
        scores += affine_scores(event_times, weights, times, evidence, starts, slopes)
    candidates = []
    for index in np.argsort(scores.ravel())[::-1]:
        i, j = np.unravel_index(index, scores.shape)
        start, slope = starts[j], slopes[i]
        if all(abs(start-v["audio_start"]) > .15 or abs(slope-v["slope"])*(mhi-mlo) > .3
               for v in candidates):
            candidates.append({"audio_start": float(start), "slope": float(slope),
                               "score": float(scores[i,j]), "audio_end": float(start+slope*(mhi-mlo))})
        if len(candidates) == 12:
            break
    return {**window, "part": part, "groups": group_counts, "candidates": candidates}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("features", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text())
    with np.load(args.features, allow_pickle=False) as saved:
        acoustic = {key: saved[key] for key in saved.files}
    if (reference["source"]["sha256"] != SCHISM_MIDI_SHA256 or
            str(acoustic["source_hash"]) != SCHISM_AUDIO_SHA256):
        raise ValueError("The source-specific correspondence presets require the audited MIDI/audio")
    definitions = [
        ("opening", 11392, 17664, 26, 29),
        ("bridge_exit", 134784, 141056, 301, 314),
        ("final_verse", 157312, 169600, 354, 363),
        ("outro", 169600, 173696, 382, 389),
        ("heavy_outro", 173696, 177664, 390, 398),
    ]
    results = []
    for name, start_tick, end_tick, low, high in definitions:
        window = {"label": name, "start_tick": start_tick, "end_tick": end_tick,
                  "midi_start": tick_seconds(reference, start_tick),
                  "midi_end": tick_seconds(reference, end_tick),
                  "audio_start_min": low, "audio_start_max": high}
        for part in ("all", "first", "second"):
            result = search(reference, acoustic, window, part)
            results.append(result)
            print(name, part, result["candidates"][0], flush=True)
    output = {"schema": "schism-local-onset-correspondence/1",
              "reference_sha256": sha256(args.reference), "features_sha256": sha256(args.features),
              "source_audio_sha256": str(acoustic["source_hash"]), "script_sha256": sha256(Path(__file__)),
              "slope_grid": [.90, 1.08, .001], "offset_step_seconds": .01,
              "interpretation": "Scores rank offsets within a given window/partition only. Group counts differ across partitions. A high score is not proof of a unique source-bar correspondence; preserve alternative peaks and cross-check structural boundaries.",
              "results": results}
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
