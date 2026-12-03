"""Compare historical crossover RMS against SciPy on local audio (no audio is stored)."""
import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audio', type=Path)
    parser.add_argument('--seconds', type=float, default=20.0)
    parser.add_argument('--bands', type=Path, help='Optional saved normalized bands from the complete recording')
    args = parser.parse_args()
    info = sf.info(args.audio)
    samples, rate = sf.read(args.audio, frames=round(args.seconds * info.samplerate), dtype='float32', always_2d=True)
    mono = np.asarray(samples.mean(axis=1), dtype='<f4')
    indices = np.round(np.arange(0, len(mono) / rate, 1 / 60) * rate).astype(int)
    expected = []
    for low, high in ((28, 180), (180, 1600), (1600, 5700)):
        band = sosfilt(butter(3, [low, min(high, rate * .48)], fs=rate, btype='bandpass', output='sos'), mono)
        energy = np.r_[0., np.cumsum(band * band)]
        window = max(1, round(.045 * rate))
        expected.append(np.sqrt((energy[indices] - energy[np.maximum(0, indices - window)]) / window))
    with tempfile.TemporaryDirectory() as temporary:
        pcm = Path(temporary) / 'mono.f32le'
        mono.tofile(pcm)
        result = subprocess.run(['cargo', 'run', '--quiet', '-p', 'runtime_core', '--example', 'historical_crossover_probe', '--', str(pcm), str(rate)], capture_output=True, text=True, check=True)
    from io import StringIO
    actual = np.loadtxt(StringIO(result.stdout))
    reference = np.column_stack(expected)
    if actual.shape != reference.shape:
        raise ValueError(f'frame alignment mismatch: {actual.shape} vs {reference.shape}')
    error = np.max(np.abs(actual - reference), axis=0)
    print(f'{len(indices)} frames, {rate} Hz; max raw RMS errors: {error}')
    if np.any(error > 5e-6):
        raise SystemExit('Rust RMS does not reproduce the fixed SciPy reference')
    if args.bands:
        if len(mono) != info.frames:
            raise ValueError('Comparing normalized bands requires the complete recording')
        saved = np.loadtxt(args.bands, dtype=np.float64)[:, :3]
        if saved.shape != actual.shape:
            raise ValueError(f'saved band alignment mismatch: {saved.shape} vs {actual.shape}')
        denominators = np.maximum(np.percentile(reference, 96, axis=0), 1e-8)
        normalized = np.clip(actual / denominators, 0, 1.5)
        band_error = np.max(np.abs(normalized - saved), axis=0)
        print(f'max normalized errors versus saved bands: {band_error}; normalizers: {denominators}')
        if np.any(band_error > 1e-5):
            raise SystemExit('Recomputed normalized bands differ from the saved data by more than 1e-5')


if __name__ == '__main__':
    main()
