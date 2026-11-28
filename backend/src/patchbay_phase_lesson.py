"""Learn continuous display phase offsets from isolated effect probes."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
import torch
from torch import nn


def examples(seed: int, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    start = rng.uniform(-np.pi, np.pi, (size, 1))
    rate = rng.uniform(0.65, 3.0, (size, 1))
    phase = start + 2 * np.pi * rate * np.arange(16) / 16
    angle = rng.uniform(-np.pi, np.pi, size)
    desired = np.clip(np.cos(phase + angle[:, None]) + rng.normal(0, 0.025, phase.shape), -1, 1)
    return (torch.tensor(np.stack((np.cos(phase), np.sin(phase), desired), axis=-1), dtype=torch.float32),
            torch.tensor(np.stack((np.cos(angle), np.sin(angle)), axis=-1), dtype=torch.float32))


class PhasePolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.predict = nn.Sequential(nn.Linear(5, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, probes: torch.Tensor) -> torch.Tensor:
        source = probes[:, :, :2]
        cross = source * probes[:, :, 2:]
        xx = source[:, :, :1].square()
        xy = source[:, :, :1] * source[:, :, 1:]
        yy = source[:, :, 1:].square()
        return self.predict(torch.cat((cross, xx, xy, yy), dim=-1).mean(dim=1))


def run(output: Path) -> dict[str, float | int]:
    torch.manual_seed(120)
    torch.set_num_threads(1)
    training, labels = examples(109, 9000)
    held, expected = examples(889, 1600)
    policy = PhasePolicy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.003)
    for _ in range(60):
        for group in torch.randperm(len(training)).split(128):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(policy(training[group]), labels[group])
            loss.backward()
            optimizer.step()
    output.mkdir(parents=True, exist_ok=True)
    path = output / "phase-offset.onnx"
    torch.onnx.export(
        policy.eval(), (held[:1],), str(path), input_names=["phase_probes"],
        output_names=["offset_vectors"], dynamic_axes={"phase_probes": {0: "source"}, "offset_vectors": {0: "source"}},
        opset_version=18, dynamo=False,
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    vectors = session.run(["offset_vectors"], {"phase_probes": held.numpy()})[0]
    with torch.no_grad():
        np.testing.assert_allclose(vectors, policy(held).numpy(), atol=1e-6)
    target = expected.numpy()
    delta = np.angle((vectors[:, 0] + 1j * vectors[:, 1]) * (target[:, 0] - 1j * target[:, 1]))
    error = np.abs(delta)
    report = {"held_out": len(held), "median_error_radians": float(np.median(error)),
              "p95_error_radians": float(np.quantile(error, 0.95)), "max_error_radians": float(error.max())}
    if report["p95_error_radians"] >= 0.04 or report["max_error_radians"] >= 0.1:
        raise RuntimeError(f"Phase offset lesson failed: {report}")
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().output), indent=2))
