"""Train a causal ranker for initial CycleBank role selection."""
import argparse
from collections.abc import Iterator
import json
import math
from pathlib import Path
from typing import TypedDict

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
import torch
from torch import nn


class Candidate(TypedDict):
    id: int
    hz: float
    confidence: float
    frequency_uncertainty: float
    age: int
    missing: int


class CandidateFrame(TypedDict):
    time: float
    modes: list[Candidate]


class Recording(TypedDict):
    recording: str
    candidate_history: list[CandidateFrame]


def timed_cases(
    recording: Recording, *, minimum_candidates: int = 2, stride: int = 12,
) -> Iterator[tuple[float, np.ndarray, np.ndarray, np.ndarray]]:
    frames = recording["candidate_history"]
    observed = [{mode["id"]: mode for mode in frame["modes"]
                 if mode["confidence"] >= 0.8 and mode["missing"] == 0} for frame in frames]
    starts: dict[int, float] = {}
    if len(frames) < 2:
        return
    horizon = round(2.0 / (frames[1]["time"] - frames[0]["time"]))
    for tick, (frame, current) in enumerate(zip(frames, observed, strict=True)):
        time = frame["time"]
        starts = {identity: starts.get(identity, time) for identity in current}
        if time < 12 or tick % stride or len(current) < minimum_candidates or tick + horizon >= len(frames):
            continue
        features, outcomes, histories = [], [], []
        for identity, mode in current.items():
            hz = mode["hz"]
            features.append([mode["confidence"], math.log(hz),
                             math.log1p(mode["frequency_uncertainty"] * 100),
                             math.log1p(mode["age"]), min(time - starts[identity], 4)])
            survival = [identity in later and abs(later[identity]["hz"] - hz) <= 0.08
                        for later in observed[tick + 1:tick + horizon + 1]]
            outcomes.append(np.mean(survival))
            histories.append(survival)
        yield time, np.array(features, dtype=np.float32), np.array(outcomes, dtype=np.float32), np.array(histories)


def cases(recording: Recording) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    for _, features, outcomes, histories in timed_cases(recording):
        yield features, outcomes, histories


def audit_bind_timing(input_path: Path, model_path: Path) -> dict[str, object]:
    recordings: list[Recording] = json.loads(input_path.read_text(encoding="utf8"))
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    report: dict[str, object] = {}
    for recording in recordings:
        candidates = []
        for time, features, _, histories in timed_cases(recording):
            scores = session.run(["survival"], {"candidates": features})[0]
            pair = np.argsort(-scores, kind="stable")[:2]
            candidates.append({
                "time": time, "predicted_weaker_role": float(scores[pair].min()),
                "observed_pair_overlap": float(histories[pair].all(axis=0).mean()),
            })
        if not candidates:
            continue
        first = candidates[0]
        deadline = first["time"] + 3
        window = [row for row in candidates if row["time"] <= deadline]
        report[recording["recording"]] = {
            "first": first,
            "deferred": next((row for row in candidates if row["time"] >= deadline
                              or row["predicted_weaker_role"] >= 0.75), None),
            "best_observed_within_three_seconds": max(window, key=lambda row: row["observed_pair_overlap"]),
        }
    return report


def run(input_path: Path, output: Path, held_names: set[str]) -> dict[str, object]:
    recordings: list[Recording] = json.loads(input_path.read_text(encoding="utf8"))
    training = [case for recording in recordings if recording["recording"] not in held_names
                for case in cases(recording)]
    if not training or not held_names.issubset({row["recording"] for row in recordings}):
        raise ValueError("Need separate training and held-out recordings")
    x = torch.from_numpy(np.concatenate([case[0] for case in training]))
    target = torch.from_numpy(np.concatenate([case[1] for case in training]))
    torch.manual_seed(77)
    torch.set_num_threads(1)
    model = nn.Sequential(nn.Linear(5, 24), nn.ReLU(), nn.Linear(24, 1), nn.Flatten(0),
                          nn.Sigmoid())
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    for _ in range(40):
        for group in torch.randperm(len(x)).split(64):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(x[group]), target[group])
            loss.backward()
            optimizer.step()
    output.mkdir(parents=True, exist_ok=True)
    path = output / "initial-role-selection.onnx"
    torch.onnx.export(model.eval(), (x[:2],), str(path), input_names=["candidates"],
                      output_names=["survival"],
                      dynamic_axes={"candidates": {0: "candidate"}, "survival": {0: "candidate"}},
                      opset_version=18, dynamo=False)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    report: dict[str, object] = {}
    for recording in recordings:
        name = recording["recording"]
        if name not in held_names:
            continue
        results = []
        for features, _, histories in cases(recording):
            predicted = session.run(["survival"], {"candidates": features})[0]
            with torch.no_grad():
                np.testing.assert_allclose(predicted, model(torch.from_numpy(features)).numpy(), atol=1e-6)
            learned = np.argsort(-predicted, kind="stable")[:2]
            confidence = np.argsort(-features[:, 0], kind="stable")[:2]
            results.append([float(histories[pair].all(axis=0).mean()) for pair in (confidence, learned)])
        if not results:
            raise RuntimeError(f"No held-out candidate pools in {name}")
        baseline, learned = np.mean(results, axis=0)
        report[name] = {"decisions": len(results), "confidence_pair_survival": float(baseline),
                        "learned_pair_survival": float(learned)}
    result: dict[str, object] = {"train_candidates": len(x), "held_out": report}
    (output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


def pair_cases(features: np.ndarray, histories: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    first, second = np.triu_indices(len(features), k=1)
    left, right = features[first], features[second]
    # Keep the input invariant to candidate ordering.
    pairs = np.concatenate((left + right, np.abs(left - right)), axis=1)
    overlap = (histories[first] & histories[second]).mean(axis=1).astype(np.float32)
    return pairs, overlap


def train_pairs(input_path: Path, output: Path, held_names: set[str], baseline_path: Path) -> dict[str, object]:
    recordings: list[Recording] = json.loads(input_path.read_text(encoding="utf8"))
    training = [
        pair_cases(features, histories)
        for recording in recordings if recording["recording"] not in held_names
        for features, _, histories in cases(recording)
    ]
    x = torch.from_numpy(np.concatenate([features for features, _ in training]))
    target = torch.from_numpy(np.concatenate([overlap for _, overlap in training]))
    torch.manual_seed(77)
    torch.set_num_threads(1)
    model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 1), nn.Flatten(0), nn.Sigmoid())
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    for _ in range(40):
        for indices in torch.randperm(len(x)).split(128):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(x[indices]), target[indices])
            loss.backward()
            optimizer.step()
    output.mkdir(parents=True, exist_ok=True)
    path = output / "paired-role-selection.onnx"
    torch.onnx.export(
        model.eval(), (x[:2],), str(path), input_names=["pairs"], output_names=["overlap"],
        dynamic_axes={"pairs": {0: "pair"}, "overlap": {0: "pair"}},
        opset_version=18, dynamo=False,
    )
    baseline = ort.InferenceSession(str(baseline_path), providers=["CPUExecutionProvider"])
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    held = {}
    for recording in recordings:
        name = recording["recording"]
        if name not in held_names:
            continue
        outcomes = []
        for features, _, histories in cases(recording):
            pairs, overlap = pair_cases(features, histories)
            scores = session.run(["overlap"], {"pairs": pairs})[0]
            with torch.no_grad():
                np.testing.assert_allclose(scores, model(torch.from_numpy(pairs)).numpy(), atol=1e-6)
            independent = baseline.run(["survival"], {"candidates": features})[0]
            top = np.argsort(-independent, kind="stable")[:2]
            outcomes.append([histories[top].all(axis=0).mean(), overlap[scores.argmax()], overlap.max()])
        if not outcomes:
            raise RuntimeError(f"No held-out candidate pools in {name}")
        held[name] = {"decisions": len(outcomes), "mean_pair_overlap": dict(zip(
            ("independent", "paired", "oracle"), np.mean(outcomes, axis=0).tolist(), strict=True,
        ))}
    if set(held) != held_names:
        raise ValueError("Missing held-out recordings")
    result: dict[str, object] = {"training_pairs": len(x), "held_out": held}
    (output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--held", nargs="+", required=True)
    parser.add_argument("--pair-baseline", type=Path)
    parser.add_argument("--audit-bind-timing", type=Path)
    args = parser.parse_args()
    if args.audit_bind_timing:
        result = audit_bind_timing(args.input, args.audit_bind_timing)
    elif args.pair_baseline:
        result = train_pairs(args.input, args.output, set(args.held), args.pair_baseline)
    else:
        result = run(args.input, args.output, set(args.held))
    print(json.dumps(result, indent=2))
