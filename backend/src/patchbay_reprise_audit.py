"""Compare browser reprise candidates against nearby windows in the same audio."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]
from scipy.signal import stft  # type: ignore[import-untyped]


def audit(audio: Path, replay_log: Path, event_key: str, duration: float = 4.0) -> list[dict]:
    with replay_log.open(encoding="utf-8-sig") as stream:
        replay = json.loads(stream.readline())
    events = replay.get(event_key) or []
    if not events:
        return []

    pcm, rate = sf.read(audio, always_2d=True)
    fft_size, hop = 4096, 512
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("Audit window must be finite and positive")
    hz, _, spectrum = stft(pcm.mean(axis=1), rate, nperseg=fft_size, noverlap=fft_size - hop)
    band = (hz >= 110) & (hz <= 1800)
    magnitude = np.abs(spectrum[band])
    pitch = np.rint(69 + 12 * np.log2(hz[band] / 440)).astype(int) % 12
    chroma = np.stack([magnitude[pitch == note].sum(axis=0) for note in range(12)], axis=1)
    chroma /= np.maximum(np.linalg.norm(chroma, axis=1, keepdims=True), 1e-10)
    flux = np.maximum(np.diff(np.arcsinh(10000 * magnitude), axis=1, prepend=0), 0).mean(axis=0)
    count = max(2, round(duration * rate / hop))

    def window(data: np.ndarray, end: float) -> np.ndarray:
        if not duration <= end <= len(pcm) / rate:
            raise ValueError(f"Window ending at {end} seconds is outside the recording")
        stop = round(end * rate / hop)
        return data[stop - count:stop]

    rows = []
    for event in events:
        ref, match = event["referenceEnd"], event["matchEnd"]
        reference_chroma, reference_flux = window(chroma, ref), window(flux, ref)

        def score(end: float) -> list[float]:
            target_flux = window(flux, end)
            onset = float(np.corrcoef(reference_flux, target_flux)[0, 1]) if (
                reference_flux.std() > 0 and target_flux.std() > 0
            ) else 0.0
            return [float(np.mean(np.sum(reference_chroma * window(chroma, end), axis=1))), onset]

        controls = np.arange(ref + duration, min(ref + 32, len(pcm) / rate), 0.25)
        controls = controls[np.abs(controls - match) > 0.25]
        observed = score(match)
        baseline = np.asarray([score(end) for end in controls])
        rows.append({
            **event, "scores": observed, "comparison_windows": len(controls),
            "percentiles": (100 * (baseline <= observed).mean(axis=0)).tolist() if len(controls) else None,
        })
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("replay_log", type=Path)
    parser.add_argument("--event-key", choices=("repriseEvents", "repriseMatches"), default="repriseEvents")
    parser.add_argument("--window-seconds", type=float, default=4.0)
    args = parser.parse_args()
    print(json.dumps({
        "metrics": ["pitch_class_cosine", "onset_correlation"],
        "window_seconds": args.window_seconds,
        "events": audit(args.audio, args.replay_log, args.event_key, args.window_seconds),
    }, indent=2, allow_nan=False))
