"""Fit the presentation lesson's zoom, rotation, and hue tracking rates."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
import torch
from torch import nn


class PresentationPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.log_gain = nn.Parameter(torch.zeros(3))

    def forward(self, errors: torch.Tensor) -> torch.Tensor:
        # A signed, bounded response with an exact hold at zero error.
        return torch.tanh(errors * self.log_gain.exp())


def examples(seed: int, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    errors = rng.normal(size=(count, 3)) * rng.choice([0.08, 0.5, 2, 12], (count, 1))
    desired = np.tanh(errors * np.array([0.65, 0.48, 0.72]))
    return torch.tensor(errors, dtype=torch.float32), torch.tensor(desired, dtype=torch.float32)


def run(output: Path) -> dict[str, object]:
    torch.set_num_threads(1)
    fit, labels = examples(81, 3600)
    held, expected = examples(391, 1200)
    model = PresentationPolicy()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.015)
    for _ in range(160):
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(model(fit), labels)
        loss.backward()
        optimizer.step()
    output.mkdir(parents=True, exist_ok=True)
    path = output / "presentation-tracking.onnx"
    torch.onnx.export(
        model.eval(), (held[:1],), str(path), input_names=["presentation_error"],
        output_names=["view_deltas"], dynamic_axes={"presentation_error": {0: "batch"}, "view_deltas": {0: "batch"}},
        opset_version=18, dynamo=False,
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    measured = session.run(["view_deltas"], {"presentation_error": held.numpy()})[0]
    with torch.no_grad():
        np.testing.assert_allclose(measured, model(held).numpy(), atol=1e-6)
    np.testing.assert_array_equal(session.run(["view_deltas"], {"presentation_error": np.zeros((1, 3), np.float32)})[0], 0)
    error = np.abs(measured - expected.numpy()).max(axis=0)
    if max(error) > 0.001:
        raise RuntimeError(f"Held-out presentation tracking error {error}")
    result = {"held_out": len(held), "max_action_error": error.tolist()}
    (output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().output), indent=2))
