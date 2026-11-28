"""Fit an oriented ellipse per source from two quadrature probes."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
import torch
from torch import nn


def examples(seed: int, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    aspect = rng.uniform(0, 1, size)
    angle = rng.uniform(-np.pi, np.pi, size)
    major = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    minor = aspect[:, None] * np.stack([-major[:, 1], major[:, 0]], axis=1)
    probes = np.concatenate([major, minor], axis=1) + rng.normal(0, 0.01, (size, 4))
    labels = np.column_stack([aspect, major])
    return torch.tensor(probes, dtype=torch.float32), torch.tensor(labels, dtype=torch.float32)


def run(output: Path) -> dict[str, object]:
    torch.manual_seed(73)
    torch.set_num_threads(1)
    train, labels = examples(18, 8000)
    held, target = examples(199, 1600)
    policy = nn.Sequential(nn.Linear(4, 40), nn.ReLU(), nn.Linear(40, 32), nn.ReLU(), nn.Linear(32, 3))
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.003)
    for _ in range(55):
        for group in torch.randperm(len(train)).split(128):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(policy(train[group]), labels[group])
            loss.backward()
            optimizer.step()
    output.mkdir(parents=True, exist_ok=True)
    path = output / "source-shape.onnx"
    torch.onnx.export(
        policy.eval(), (held[:1],), str(path), input_names=["shape_probes"],
        output_names=["shape"], dynamic_axes={"shape_probes": {0: "source"}, "shape": {0: "source"}},
        opset_version=18, dynamo=False,
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    shaped = session.run(["shape"], {"shape_probes": held.numpy()})[0]
    with torch.no_grad():
        np.testing.assert_allclose(shaped, policy(held).numpy(), atol=1e-6)
    desired = target.numpy()
    aspect_error = np.abs(shaped[:, 0].clip(0, 1) - desired[:, 0])
    angle_error = np.abs(np.angle(
        (shaped[:, 1] + 1j * shaped[:, 2]) * (desired[:, 1] - 1j * desired[:, 2])
    ))
    q_aspect, q_angle = float(np.quantile(aspect_error, 0.95)), float(np.quantile(angle_error, 0.95))
    if max(q_aspect, q_angle) > 0.035:
        raise RuntimeError(f"Source-shape lesson failed: {q_aspect}, {q_angle}")
    result: dict[str, object] = {"held_out": len(held), "p95_aspect_error": q_aspect, "p95_orientation_error_radians": q_angle}
    (output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().output), indent=2))
