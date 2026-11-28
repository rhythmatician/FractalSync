"""Learn short-window role support from recorded CycleBank replays."""

import argparse
import json
from pathlib import Path
from typing import TypedDict

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
import torch
from torch import nn


class Tick(TypedDict):
    present: list[bool]


class Recording(TypedDict):
    recording: str
    physics_inputs: list[Tick]


def examples(recording: Recording) -> tuple[np.ndarray, np.ndarray]:
    present = np.asarray([tick["present"] for tick in recording["physics_inputs"]], dtype=np.float32)
    windows: list[np.ndarray] = []
    outcomes: list[float] = []
    for end in range(8, len(present) - 16, 4):
        recent = present[end - 8:end]
        if not recent[-1].any():
            continue
        windows.extend(recent.T)
        outcomes.extend(present[end:end + 16].mean(axis=0))
    return np.asarray(windows, dtype=np.float32).reshape(-1, 8), np.asarray(outcomes, dtype=np.float32)


def run(input_path: Path, output: Path, held: set[str]) -> dict[str, object]:
    recordings: list[Recording] = json.loads(input_path.read_text(encoding="utf8"))
    train = [examples(recording) for recording in recordings if recording["recording"] not in held]
    if not train or not held or not held <= {recording["recording"] for recording in recordings}:
        raise ValueError("Expected training and held-out recordings")
    x, y = [torch.from_numpy(np.concatenate(columns)) for columns in zip(*train, strict=True)]
    torch.manual_seed(87)
    torch.set_num_threads(1)
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 1), nn.Flatten(0), nn.Sigmoid())
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    for _ in range(40):
        for batch in torch.randperm(len(x)).split(64):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(x[batch]), y[batch])
            loss.backward()
            optimizer.step()
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "role-reentry.onnx"
    torch.onnx.export(
        model.eval(), (x[:2],), str(model_path), input_names=["recent_presence"],
        output_names=["survival"], opset_version=18, dynamo=False,
        dynamic_axes={"recent_presence": {0: "roles"}, "survival": {0: "roles"}},
    )
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    report: dict[str, object] = {}
    for recording in recordings:
        name = recording["recording"]
        if name not in held:
            continue
        features, truth = examples(recording)
        predicted = session.run(["survival"], {"recent_presence": features})[0]
        with torch.no_grad():
            np.testing.assert_allclose(predicted, model(torch.from_numpy(features)).numpy(), atol=1e-6)
        eligible = features[:, -1] == 1
        scores = predicted[eligible]
        observed = truth[eligible]
        decisions = scores >= 0.75
        baseline = features[eligible].mean(axis=1)
        baseline_decisions = baseline >= 0.75
        report[name] = {
            "observed_roles": len(scores),
            "mean_absolute_error": float(np.abs(scores - observed).mean()),
            "recent_fraction_mean_absolute_error": float(np.abs(baseline - observed).mean()),
            "baseline_accepted": int(baseline_decisions.sum()),
            "baseline_accepted_survival": float(observed[baseline_decisions].mean()) if baseline_decisions.any() else None,
            "accepted": int(decisions.sum()),
            "accepted_survival": float(observed[decisions].mean()) if decisions.any() else None,
        }
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--held", nargs="+", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.input, args.output, set(args.held)), indent=2))
