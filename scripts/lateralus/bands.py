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
    args = parser.parse_args()
    audio, rate = sf.read(args.audio, dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    frames = np.round(np.arange(0, len(mono) / rate, 1 / 60) * rate).astype(int)
    window = max(1, round(0.045 * rate))
    columns = []
    for low, high in [(28, 180), (180, 1600), (1600, 5700)]:
        band = sosfilt(butter(3, [low, high], fs=rate, btype="bandpass", output="sos"), mono)
        energy = np.r_[0, np.cumsum(band * band)]
        rms = np.sqrt((energy[frames] - energy[np.maximum(0, frames - window)]) / window)
        full_scale = max(np.percentile(rms, 96), 1e-8)
        columns.append(np.clip(rms / full_scale, 0, 1.5))
    np.savetxt(args.output, np.stack(columns, axis=1), fmt="%.5f")


if __name__ == "__main__":
    main()
