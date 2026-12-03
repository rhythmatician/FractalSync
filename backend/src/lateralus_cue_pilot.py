"""Fine-tune the tutorial reprise ranker for causal phrase cue recognition."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort  # type: ignore[import-untyped]
import runtime_core as rc
import soundfile as sf  # type: ignore[import-untyped]
from scipy.signal import resample_poly  # type: ignore[import-untyped]
import torch
from torch import nn

WINDOW = 48
STRIDE = 5
TRAIN = ("studio", "WvFEq7-V8Ms", "cwiWd4WbTkQ")
HELD = "XrfUXjBw8Zo"
PERIODS = (1, 2, 3, 5, 8, 13)


def features(path: Path) -> tuple[np.ndarray, np.ndarray]:
    clock = rc.AnalysisTimebase()
    width = rc.FeatureExtractor().num_features_per_frame()
    times, rows = [], []
    pcm, rate = sf.read(path, dtype="float32", always_2d=True)
    mono = resample_poly(pcm.mean(axis=1), rc.SAMPLE_RATE, rate).astype(np.float32)
    for start in range(0, len(mono), rc.SAMPLE_RATE):
        for tick in clock.ingest(mono[start:start + rc.SAMPLE_RATE], rc.SAMPLE_RATE, start):
            times.append(tick["timeSeconds"])
            rows.append([*tick["repriseChroma"], tick["features"][-width + 4]])
    return np.asarray(times), np.asarray(rows)


def similarity(template: list[list[float]], window: list[list[float]]) -> list[float]:
    result = rc.reprise_spectral_similarity(template, window)
    if result is None:
        raise ValueError("Invalid reprise window")
    return result


def run(inputs: Path, checkpoint: Path, annotations: Path, output: Path) -> None:
    paths = json.loads(inputs.read_text(encoding="utf-8"))
    spans = json.loads(annotations.read_text(encoding="utf-8"))
    kinds = PERIODS
    torch.manual_seed(285)
    torch.set_num_threads(1)
    sessions = ort.SessionOptions()
    sessions.intra_op_num_threads = 1
    baseline = ort.InferenceSession(str(checkpoint), sessions, providers=["CPUExecutionProvider"])
    ranker = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1), nn.Sigmoid())
    ranker.load_state_dict({item.name: torch.from_numpy(numpy_helper.to_array(item).copy())
                            for item in onnx.load(str(checkpoint)).graph.initializer})
    output.mkdir(parents=True, exist_ok=True)

    def load(track: str):
        times, rows = features(Path(paths[track]))
        selected = np.arange(WINDOW - 1, len(times), STRIDE)
        windows = [rows[i-WINDOW+1:i+1].tolist() for i in selected]
        stamps = times[selected]
        track_spans = [row for row in spans if row["track"] == track]
        labels = np.zeros(len(stamps), dtype=np.int64)
        mask = np.zeros(len(stamps), dtype=bool)
        for row in track_spans:
            start, end = row["start_seconds"], row["end_seconds"]
            trim = min(.18, (end-start)*.2)
            inside = (stamps >= start+trim) & (stamps < end-trim)
            mask |= (stamps >= start) & (stamps < end)
            if row["syllables"] in PERIODS:
                labels[inside] = row["syllables"]
        print(track, len(windows), int(np.count_nonzero(labels)), flush=True)
        return windows, stamps, labels, mask, track_spans

    training = {track: load(track) for track in TRAIN}
    references = []
    for track, (windows, stamps, labels, _, track_spans) in training.items():
        for row in track_spans:
            middle = (row["start_seconds"]+row["end_seconds"])/2
            idx = int(np.argmin(abs(stamps-middle)))
            if labels[idx] == row["syllables"]:
                references.append((track, int(labels[idx]), windows[idx]))
    rng = np.random.default_rng(285)
    evidence, expected = [], []
    for track, (windows, _, labels, mask, _) in training.items():
        positive = np.flatnonzero(labels)
        negative = np.flatnonzero(~mask)
        samples = np.concatenate([positive, rng.choice(negative, len(positive), replace=False)])
        for idx in samples:
            for owner, kind, template in references:
                if owner != track:
                    evidence.append(similarity(template, windows[idx]))
                    expected.append(float(labels[idx] == kind))
    x = torch.tensor(evidence, dtype=torch.float32)
    y = torch.tensor(expected, dtype=torch.float32).reshape(-1, 1)
    with torch.no_grad():
        np.testing.assert_allclose(ranker(x[:64]).numpy(),
                                   baseline.run(None, {"spectral_similarity": x[:64].numpy()})[0],
                                   atol=1e-6)
    weight = torch.where(y == 1, .5/y.mean(), .5/(1-y.mean()))
    optimizer = torch.optim.Adam(ranker.parameters(), lr=.003)
    for _ in range(100):
        optimizer.zero_grad()
        loss = nn.functional.binary_cross_entropy(ranker(x), y, weight=weight)
        loss.backward()
        optimizer.step()
    path = output/"cue-ranker.onnx"
    torch.onnx.export(ranker.eval(), (x[:1],), str(path), input_names=["spectral_similarity"],
                     output_names=["reprise"], dynamic_axes={"spectral_similarity": {0: "batch"},
                                                             "reprise": {0: "batch"}},
                     opset_version=18, dynamo=False)
    (output/"templates.json").write_text(json.dumps(references), encoding="utf-8")
    print("Training complete. Scoring holdout.", flush=True)

    windows, stamps, labels, mask, track_spans = load(HELD)
    evaluation = np.flatnonzero(labels)
    matrix = np.asarray([[similarity(template, windows[idx]) for _, _, template in references]
                         for idx in evaluation], dtype=np.float32)
    target = labels[evaluation]
    owners = np.asarray([kind for _, kind, _ in references])
    training_labels = np.concatenate([entry[2] for entry in training.values()])
    majority = int(np.bincount(training_labels[training_labels > 0]).argmax())
    score_report: dict[str, dict[str, int | float]] = {}
    report = {"training": TRAIN, "holdout": HELD, "training_pairs": len(x),
              "templates": len(references), "classes": kinds,
              "holdout_phrase_samples": len(evaluation),
              "training_majority_period": majority,
              "training_majority_accuracy": float(np.mean(target == majority)), "scores": score_report}
    for name, model in [("tutorial_ranker", baseline),
                        ("fine_tuned_ranker", ort.InferenceSession(str(path), sessions,
                                                                  providers=["CPUExecutionProvider"]))]:
        scores = model.run(None, {"spectral_similarity": matrix.reshape(-1, 2)})[0]
        prediction = owners[scores.reshape(len(evaluation), -1).argmax(axis=1)]
        correct = prediction == target
        phrase_scores = [correct[(stamps[evaluation]>=row["start_seconds"])
                                 & (stamps[evaluation]<row["end_seconds"])].tolist()
                         for row in track_spans]
        score_report[name] = {"target_accuracy": float(correct.mean()),
                                  "phrase_mean_accuracy": float(np.mean([np.mean(p) for p in phrase_scores if p])),
                                  "phrases_scored": sum(bool(p) for p in phrase_scores)}
    (output/"report.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("inputs", "checkpoint", "annotations", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.inputs, args.checkpoint, args.annotations, args.output)
