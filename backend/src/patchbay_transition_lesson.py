"""Train causal routing changes from recent two-source support."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
import torch
from torch import nn


def examples(seed: int, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    held = rng.integers(0, 2, size)
    count = rng.integers(0, 33, size)
    support = count / 32
    decision = np.where(held == 1, count >= 14, count >= 24)
    return (torch.tensor(np.stack([support, held], axis=1), dtype=torch.float32),
            torch.tensor(decision[:, None], dtype=torch.float32))


def run(output: Path) -> dict[str, float | int]:
    torch.manual_seed(220)
    torch.set_num_threads(1)
    train, labels = examples(33, 2600)
    held, expected = examples(94, 1000)
    model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1), nn.Sigmoid())
    optimizer = torch.optim.Adam(model.parameters(), lr=0.009)
    for _ in range(100):
        for indices in torch.randperm(len(train)).split(96):
            optimizer.zero_grad()
            loss = nn.functional.binary_cross_entropy(model(train[indices]), labels[indices])
            loss.backward()
            optimizer.step()

    output.mkdir(parents=True, exist_ok=True)
    path = output / "routing-transition.onnx"
    torch.onnx.export(
        model.eval(), (held[:1],), str(path), input_names=["routing_context"],
        output_names=["rotate"], dynamic_axes={"routing_context": {0: "batch"}, "rotate": {0: "batch"}},
        opset_version=18, dynamo=False,
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    scores = session.run(["rotate"], {"routing_context": held.numpy()})[0]
    with torch.no_grad():
        np.testing.assert_allclose(scores, model(held).numpy(), atol=1e-6)
    accuracy = float(np.mean((scores >= 0.5) == expected.numpy()))
    # Exhaust the reachable support counts in both held routings.
    exhaustive = np.array([[k / 32, previous] for previous in (0, 1) for k in range(33)], np.float32)
    predictions = session.run(["rotate"], {"routing_context": exhaustive})[0].ravel() >= 0.5
    expected_exhaustive = np.array([k >= minimum for minimum in (24, 14) for k in range(33)])
    np.testing.assert_array_equal(predictions, expected_exhaustive)
    result = {"held_out": len(held), "accuracy": accuracy, "exhaustive_contexts": len(exhaustive)}
    (output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().output), indent=2))
