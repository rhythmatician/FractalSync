"""Prepare 60 Hz RMS channels from the local rehearsal master."""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--guitar-stem", type=Path)
    parser.add_argument("--guitar-offset", type=float, default=0., help="Stem start on the studio audio clock")
    args = parser.parse_args()
    audio, rate = sf.read(args.audio, dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    frames = np.round(np.arange(0, len(mono) / rate, 1 / 60) * rate).astype(int)
    columns = []
    for low, high, window_seconds in [
        (28, 180, 0.045),
        (180, 1600, 0.045),
        (1600, 5700, 0.045),
        # Use a shorter window in the cymbal band to preserve the hi-hat attack.
        (5500, 12000, 0.020),
    ]:
        window = max(1, round(window_seconds * rate))
        high = min(high, rate * 0.48)
        if high <= low:
            columns.append(np.zeros(len(frames)))
            continue
        band = sosfilt(butter(3, [low, high], fs=rate, btype="bandpass", output="sos"), mono)
        energy = np.r_[0, np.cumsum(band * band)]
        rms = np.sqrt((energy[frames] - energy[np.maximum(0, frames - window)]) / window)
        full_scale = max(np.percentile(rms, 96), 1e-8)
        columns.append(np.clip(rms / full_scale, 0, 1.5))
    if args.guitar_stem:
        guitar, guitar_rate = sf.read(args.guitar_stem, dtype="float32", always_2d=True)
        band = sosfilt(butter(3, [550, 3200], fs=guitar_rate, btype="bandpass", output="sos"), guitar, axis=0)
        energy = np.r_[0., np.cumsum(np.mean(band * band, axis=1))]
        stem_frames = np.round((np.arange(len(frames)) / 60 - args.guitar_offset) * guitar_rate).astype(int)
        end = stem_frames.clip(0, len(guitar))
        window = round(.055 * guitar_rate)
        start = (stem_frames - window).clip(0, len(guitar))
        rms = np.sqrt((energy[end] - energy[start]) / window)
        scale = max(np.percentile(rms[(stem_frames > window) & (stem_frames < len(guitar))], 92), 1e-8)
        columns.append(np.clip(rms / scale, 0., 1.5))
    np.savetxt(args.output, np.stack(columns, axis=1), fmt="%.5f")


if __name__ == "__main__":
    main()
