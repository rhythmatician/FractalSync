#!/usr/bin/env python3
"""Reference-guided acoustic rate audit for preselected Schism interiors.

This is retrospective evaluation annotation, never model input. The musical
quarter scale and narrow tempo range are supplied by the scores and preliminary
inspection. Agreement among bands/harmonics is not independent replication or
a calibrated confidence interval. Absolute beat and bar phase remain unknown.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import signal

from align_schism_reference import SCHISM_AUDIO_SHA256


WINDOWS = [
    ("opening_riff", 28.0, 40.0, 6),
    ("final_verse_early", 362.0, 372.0, 6),
    ("final_verse_late", 374.0, 384.0, 6),
    ("outro", 387.0, 393.0, 4),
    ("heavy_outro", 396.0, 402.5, 4),
]
SOURCE_SHA256 = SCHISM_AUDIO_SHA256
RATE_RANGE = (1.72, 1.98)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rate_peaks(values: np.ndarray, sample_rate: float, order: int) -> tuple[dict, np.ndarray, np.ndarray]:
    """Report a bounded spectral peak and competing local maxima, not validity."""
    frequency, power = signal.periodogram(values, fs=sample_rate, window="hann", nfft=65536)
    use = (frequency >= RATE_RANGE[0]*order) & (frequency <= RATE_RANGE[1]*order)
    rate, band_power = frequency[use]/order, power[use]
    peak = int(np.argmax(band_power))
    candidates, _ = signal.find_peaks(band_power)
    if peak not in candidates:
        candidates = np.r_[candidates, peak]
    candidates = candidates[np.argsort(band_power[candidates])[::-1]]
    top = [{"quarter_bpm": float(rate[i]*60), "power": float(band_power[i])}
           for i in candidates[:5]]
    above_half = band_power >= band_power[peak]/2
    left = right = peak
    while left > 0 and above_half[left-1]:
        left -= 1
    while right+1 < len(rate) and above_half[right+1]:
        right += 1
    return ({"quarter_rate_hz": float(rate[peak]), "quarter_bpm": float(rate[peak]*60),
             "harmonic_order_supplied": order, "peak_power": float(band_power[peak]),
             "at_search_boundary": peak in (0, len(rate)-1),
             "half_power_width_bpm": float((rate[right]-rate[left])*60),
             "candidate_peaks": top}, rate, band_power)


def build(features: Path, output: Path, curves: Path) -> dict:
    with np.load(features, allow_pickle=False) as saved:
        if str(saved["source_hash"]) != SOURCE_SHA256:
            raise ValueError("This preset refers to a different source recording")
        times, novelty = saved["novelty_time"], saved["novelty"]
    differences = np.diff(times)
    if not np.allclose(differences, differences[0], atol=1e-9, rtol=1e-9):
        raise ValueError("Novelty time grid is not uniform")
    fs = 1/float(differences[0])
    intervals, all_curves = [], {}
    for label, start, end, phrase_quarters in WINDOWS:
        observations, halves = [], []
        for part, left, right in [("whole", start, end), ("first", start, (start+end)/2),
                                   ("second", (start+end)/2, end)]:
            use = (times >= left) & (times < right)
            rows = []
            # The lowest band is dominated by bass fundamentals and kick shape;
            # retain it separately below instead of using it to set this rate.
            for band in (1, 2, 3, 4):
                for order in (2, 6):
                    peak, rate, power = rate_peaks(novelty[band, use], fs, order)
                    rows.append({"band_index": band, **peak})
                    key = f"{label}__{part}__band{band}__order{order}"
                    all_curves[key+"__rate_hz"] = rate
                    all_curves[key+"__power"] = power
            if part == "whole":
                observations = rows
            else:
                halves.append({"part": part, "start": left, "end": right,
                               "median_quarter_rate_hz": float(np.median([r["quarter_rate_hz"] for r in rows])),
                               "observations": rows})
        rates = [row["quarter_rate_hz"] for row in observations]
        central = float(np.median(rates))
        checks = rates+[h["median_quarter_rate_hz"] for h in halves]
        sensitivity = max(.01, max(abs(rate/central-1) for rate in checks))
        lower_band = []
        use = (times >= start) & (times < end)
        for order in (2, 6):
            peak, rate, power = rate_peaks(novelty[0, use], fs, order)
            lower_band.append(peak)
            all_curves[f"{label}__low_check_order{order}__rate_hz"] = rate
            all_curves[f"{label}__low_check_order{order}__power"] = power
        roles = [{"name": "phrase", "cycles_per_quarter": 1/phrase_quarters},
                 {"name": "quarter", "cycles_per_quarter": 1.0},
                 {"name": "eighth", "cycles_per_quarter": 2.0}]
        if label != "opening_riff":
            roles.append({"name": "eighth_triplet_grid", "cycles_per_quarter": 3.0})
            roles.append({"name": "sixteenth_triplet", "cycles_per_quarter": 6.0})
        intervals.append({
            "label": label, "audio_start": start, "audio_end": end,
            "quarter_rate_hz": central, "quarter_bpm": 60*central,
            "quarter_phase_at_start": 0.0,
            "source_status": "rate_only_phase_unverified",
            "rate_uncertainty_fraction": sensitivity,
            "roles": roles,
            "role_note": "3q is the coarser every-other-point grid of the sixteenth-triplet lattice. Candidate grid proximity does not assert an audible accent or independent oscillator at every listed level.",
            "phase_note": "Zero is an arbitrary diagnostic gauge; no beat or bar origin is asserted.",
            "rate_sensitivity_definition": "Maximum relative deviation of whole-window band/harmonic peaks and each half-window median from whole-window median, with1%floor. This is not a probability or confidence interval.",
            "whole_window_peaks": observations, "half_window_checks": halves,
            "excluded_low_band_checks": lower_band,
        })
    np.savez_compressed(curves, **all_curves)
    result = {
        "schema": "schism-evaluation-reference/1", "source_audio_sha256": SOURCE_SHA256,
        "features_sha256": sha256(features), "script_sha256": sha256(Path(__file__)),
        "curves_sha256": sha256(curves), "rate_range_prior_hz": list(RATE_RANGE),
        "method": "Score-guided quarter-rate estimates from short-window spectral novelty, four bands and supplied harmonic orders2and6; retain whole/half-window peak sensitivity and all spectral curves.",
        "band_ranges_hz": [[35,180],[180,500],[500,2000],[2000,6000],[6000,10000]],
        "rate_setting_band_indices": [1,2,3,4],
        "spectral_window": "Hann; nfft65536 zero padding interpolates the spectrum but creates no new resolution",
        "selection": "Fixed interiors were selected by inspecting source scores/MIDI and audio transients before native clock-rate results; exploratory on this recording, not preregistered or independent generalization evidence.",
        "limitations": [
            "Global MIDI/audio bar correspondence is not required or claimed for these rate-only interiors.",
            "The supplied quarter scale and narrow search interval do not test half/double tempo or discover meter.",
            "Channels and harmonic peaks share events; their agreement is not independent replication.",
            "A spectral peak can reflect another periodic component; retained competitor curves and onset correspondence limit interpretation.",
            "The spectral reference is offline and separate from the unchanged canonical native trace; no player input or runtime feature changes.",
        ], "evaluation_intervals": intervals,
    }
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("curves", type=Path)
    args = parser.parse_args()
    result = build(args.features, args.output, args.curves)
    for row in result["evaluation_intervals"]:
        print(row["label"], "BPM", row["quarter_bpm"], "sensitivity", row["rate_uncertainty_fraction"], flush=True)


if __name__ == "__main__":
    main()
