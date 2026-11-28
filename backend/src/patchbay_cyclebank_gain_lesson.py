"""Train gain selection on causal CycleBank windows from separate recordings."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
import runtime_core
import torch
from torch import nn

from typing import TYPE_CHECKING

if TYPE_CHECKING or __package__:
    from .patchbay_lesson import FixedBindingInference
else:
    from patchbay_lesson import FixedBindingInference


def load_windows(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    inputs: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for recording in json.loads(path.read_text(encoding="utf8")):
        stream = recording["physics_inputs"]
        for start in range(0, len(stream) - 31, 4):
            window = np.array([row["phases"] for row in stream[start:start + 32]])
            present = np.count_nonzero(
                [row["present"] for row in stream[start:start + 32]], axis=0,
            ) >= 8
            packed = runtime_core.patchbay_tutorial_gain_window(window.tolist())
            if packed is None:
                raise ValueError(f"Invalid gain window at tick {start}")
            normalized = np.asarray(packed).reshape(2, 32)
            # Include each role in either input slot without changing its label.
            inputs.extend((normalized.ravel(), normalized[::-1].ravel()))
            targets.extend((present, present[::-1]))
    return torch.tensor(np.array(inputs), dtype=torch.float32), torch.tensor(np.array(targets), dtype=torch.float32)


def run(train_file: Path, held_file: Path, baseline: Path, output: Path) -> dict[str, object]:
    torch.manual_seed(36)
    torch.set_num_threads(1)
    train, labels = load_windows(train_file)
    held, expected = load_windows(held_file)
    model = nn.Sequential(
        nn.Unflatten(1, (2, 32)), nn.Linear(32, 24), nn.ReLU(),
        nn.Linear(24, 1), nn.Sigmoid(), nn.Flatten(1),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
    for _ in range(55):
        for group in torch.randperm(len(train)).split(64):
            optimizer.zero_grad()
            loss = nn.functional.binary_cross_entropy(model(train[group]), labels[group])
            loss.backward()
            optimizer.step()
    policy = FixedBindingInference(model).eval()
    output.mkdir(parents=True, exist_ok=True)
    path = output / "cyclebank-gains.onnx"
    torch.onnx.export(
        policy, (held[:1],), str(path), input_names=["source_windows"], output_names=["gains"],
        dynamic_axes={"source_windows": {0: "batch"}, "gains": {0: "batch"}},
        opset_version=18, dynamo=False,
    )

    def predict(model_path: Path) -> np.ndarray:
        runtime = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        return runtime.run(["gains"], {"source_windows": held.numpy()})[0]

    current = predict(path)
    with torch.no_grad():
        np.testing.assert_allclose(current, policy(held).numpy(), atol=1e-6)
    expected_mask = expected.numpy().astype(bool)

    def metrics(gains: np.ndarray) -> dict[str, float]:
        enabled = gains >= 0.5
        positive = expected_mask.all(axis=1)
        return {
            "exact_pair_accuracy": float((enabled == expected_mask).all(axis=1).mean()),
            "both_active_recall": float(enabled[positive].all(axis=1).mean()),
            "missing_role_mute": float((~enabled[~expected_mask]).mean()),
        }

    result = {"train_windows": len(train), "held_windows": len(held),
              "baseline": metrics(predict(baseline)), "trained": metrics(current)}
    (output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--held", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.train, args.held, args.baseline, args.output), indent=2))
