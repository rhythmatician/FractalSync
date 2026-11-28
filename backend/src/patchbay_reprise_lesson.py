"""Test recognition of a returned excerpt against active distractors from the same track."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
from scipy.signal import resample_poly  # type: ignore[import-untyped]
import soundfile as sf  # type: ignore[import-untyped]
import torch
from torch import nn

import runtime_core as rc

WINDOW = 48


def frames(pcm: np.ndarray) -> np.ndarray:
    extractor = rc.FeatureExtractor()
    return np.array(extractor.extract_windowed_features(pcm.tolist(), 1), dtype=np.float32)


def spectral_frames(pcm: np.ndarray) -> np.ndarray:
    clock = rc.AnalysisTimebase()
    width = rc.FeatureExtractor().num_features_per_frame()
    rows: list[list[float]] = []
    for start in range(0, len(pcm), rc.SAMPLE_RATE):
        for tick in clock.ingest(pcm[start:start + rc.SAMPLE_RATE], rc.SAMPLE_RATE, start):
            latest = tick["features"][-width:]
            rows.append([*latest, *tick["repriseChroma"], latest[4]])
    return np.asarray(rows, dtype=np.float32)


def spectral_similarity(reference: np.ndarray, current: np.ndarray) -> np.ndarray:
    cues = rc.reprise_spectral_similarity(reference[:, -13:].tolist(), current[:, -13:].tolist())
    if cues is None:
        raise ValueError("Invalid spectral reprise window")
    return np.asarray(cues, dtype=np.float32)


def similarity(reference: np.ndarray, current: np.ndarray) -> np.ndarray:
    reference = reference - reference.mean(axis=0)
    current = current - current.mean(axis=0)
    norm = np.linalg.norm(reference, axis=0) * np.linalg.norm(current, axis=0)
    return (reference * current).sum(axis=0) / np.maximum(norm, 1e-8)


def examples(path: Path, seed: int, stretch_percent: int = 100, *, hard_negatives: bool = False, spectral: bool = False) -> tuple[np.ndarray, np.ndarray]:
    pcm, rate = sf.read(path, frames=24 * sf.info(path).samplerate, dtype="float32", always_2d=True)
    pcm = resample_poly(pcm.mean(axis=1), rc.SAMPLE_RATE, rate).astype(np.float32)
    extract = spectral_frames if spectral else frames
    compare = spectral_similarity if spectral else similarity
    reference = extract(pcm)
    # Attenuation simulates the same music returning at a different level.
    stretched = resample_poly(pcm, stretch_percent, 100).astype(np.float32)
    versions = [extract(stretched * level) for level in (0.36, 0.68, 0.94)]
    rng = np.random.default_rng(seed)
    data, labels = [], []
    starts = np.arange(20, len(reference) - WINDOW - 3, 8)
    for start in starts:
        original = reference[start:start + WINDOW]
        if np.mean(original[:, 2]) < 0.05:
            continue
        # Choose active within-track negatives at least a window away.
        alternatives = [other for other in starts if abs(other - start) >= WINDOW
                        and abs(reference[other:other + WINDOW, 2].mean() - original[:, 2].mean()) < 0.08]
        if not alternatives:
            continue
        selected: list[int] = [int(rng.choice(alternatives))]
        if hard_negatives:
            # Include the most similar shifted window in the training recording.
            # Shortlisting uses only the unaugmented reference features.
            closest = max(alternatives, key=lambda other: float(
                compare(original, reference[other:other + WINDOW]).mean()
            ))
            if closest not in selected:
                selected.append(int(closest))
        for version in versions:
            for label, trial in [(1, int(start))] + [(0, other) for other in selected]:
                jitter = int(rng.integers(-1, 2))
                center = (trial + (WINDOW - 1) / 2) * stretch_percent / 100
                aligned = round(center - (WINDOW - 1) / 2) + jitter
                comparison = version[aligned:aligned + WINDOW]
                if len(comparison) != WINDOW:
                    continue
                data.append(compare(original, comparison))
                labels.append(label)
    return np.asarray(data, dtype=np.float32), np.asarray(labels, dtype=np.float32)[:, None]


def run(training: list[Path], held: list[Path], output: Path, augment_tempo: bool = False, *, hard_negatives: bool = False, spectral: bool = False) -> dict[str, object]:
    if set(training) & set(held):
        raise ValueError("Training and held-out recordings must be disjoint")
    stretches = (96, 100, 104) if augment_tempo else (100,)
    datasets = [examples(path, 202 + i, stretch, hard_negatives=hard_negatives, spectral=spectral)
                for i, path in enumerate(training) for stretch in stretches]
    x = torch.from_numpy(np.concatenate([row[0] for row in datasets]))
    labels = torch.from_numpy(np.concatenate([row[1] for row in datasets]))
    torch.manual_seed(305)
    torch.set_num_threads(1)
    model = nn.Sequential(nn.Linear(x.shape[1], 16), nn.ReLU(), nn.Linear(16, 1), nn.Sigmoid())
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(50):
        for sample in torch.randperm(len(x)).split(96):
            optimizer.zero_grad()
            loss = nn.functional.binary_cross_entropy(model(x[sample]), labels[sample])
            loss.backward()
            optimizer.step()
    output.mkdir(parents=True, exist_ok=True)
    path = output / "reprise-recognition.onnx"
    input_name = "spectral_similarity" if spectral else "similarity"
    torch.onnx.export(model.eval(), (x[:1],), str(path), input_names=[input_name], output_names=["reprise"],
                      dynamic_axes={input_name: {0: "batch"}, "reprise": {0: "batch"}},
                      opset_version=18, dynamo=False)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    result: dict[str, object] = {}
    for i, track in enumerate(held):
        evidence, truth = examples(track, 773 + i, spectral=spectral)
        score = session.run(["reprise"], {input_name: evidence})[0]
        with torch.no_grad():
            np.testing.assert_allclose(score, model(torch.from_numpy(evidence)).numpy(), atol=1e-6)
        accepted = score >= 0.5
        result[track.stem] = {"comparisons": len(evidence),
                             "matched_recall": float(accepted[truth == 1].mean()),
                             "distractor_false_acceptance": float(accepted[truth == 0].mean())}
    (output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--held", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--augment-tempo", action="store_true")
    parser.add_argument("--hard-negatives", action="store_true")
    parser.add_argument("--spectral", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.train, args.held, args.output, args.augment_tempo, hard_negatives=args.hard_negatives, spectral=args.spectral), indent=2))
