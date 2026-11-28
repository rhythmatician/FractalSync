"""Fit Kepler articulation from signed eccentric-anomaly timing probes."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
import torch
from torch import nn


def examples(seed: int, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    eccentricity = rng.uniform(0.0, 0.85, (count, 1))
    eccentricity[: count // 5] = 0
    angle = rng.uniform(-np.pi, np.pi, (count, 16))
    shift = eccentricity * np.sin(angle) + rng.normal(0, 0.015, angle.shape)
    probes = np.stack((np.sin(angle), shift), axis=-1)
    return torch.tensor(probes, dtype=torch.float32), torch.tensor(eccentricity, dtype=torch.float32)


class KeplerPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.decode = nn.Sequential(nn.Linear(2, 24), nn.ReLU(), nn.Linear(24, 1))

    def estimate(self, probes: torch.Tensor) -> torch.Tensor:
        sine, shift = probes.unbind(dim=-1)
        statistics = torch.stack(((sine * shift).mean(dim=1), sine.square().mean(dim=1)), dim=-1)
        return self.decode(statistics)

    def forward(self, probes: torch.Tensor) -> torch.Tensor:
        estimate = self.estimate(probes).clamp(0, 0.85)
        return torch.where(estimate < 0.025, torch.zeros_like(estimate), estimate)


def run(output: Path) -> dict[str, float | int]:
    torch.manual_seed(337)
    torch.set_num_threads(1)
    train, targets = examples(81, 8000)
    held, expected = examples(745, 1600)
    policy = KeplerPolicy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.003)
    for _ in range(80):
        for batch in torch.randperm(len(train)).split(128):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(policy.estimate(train[batch]), targets[batch])
            loss.backward()
            optimizer.step()
    output.mkdir(parents=True, exist_ok=True)
    path = output / "kepler-articulation.onnx"
    torch.onnx.export(
        policy.eval(), (held[:1],), str(path), input_names=["timing_probes"],
        output_names=["eccentricity"], dynamic_axes={"timing_probes": {0: "source"}, "eccentricity": {0: "source"}},
        opset_version=18, dynamo=False,
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    predicted = session.run(["eccentricity"], {"timing_probes": held.numpy()})[0]
    with torch.no_grad():
        np.testing.assert_allclose(predicted, policy(held).numpy(), atol=1e-6)
    targets_np = expected.numpy()
    p95 = float(np.quantile(np.abs(predicted - targets_np), 0.95))
    disabled = float(np.mean(predicted[targets_np == 0] == 0))
    if p95 > 0.025 or disabled < 0.98:
        raise RuntimeError(f"Kepler lesson missed tolerance: {p95=}, {disabled=}")
    result = {"held_out": len(held), "p95_eccentricity_error": p95, "uniform_timing_exact_mute": disabled}
    (output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().output), indent=2))
