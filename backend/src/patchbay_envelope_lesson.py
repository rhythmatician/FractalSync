"""Train the patch-bay envelope control on requested relative excursion."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
import torch
from torch import nn

LEVELS = np.linspace(0.0, 1.0, 5)


def examples(seed: int, per_level: int) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(len(LEVELS)), per_level)
    tick = np.arange(16) / 16
    phase = rng.uniform(0, 2 * np.pi, (len(labels), 1))
    rate = rng.uniform(0.8, 3.0, (len(labels), 1))
    rms = np.clip(
        rng.uniform(0.30, 0.60, (len(labels), 1))
        + rng.uniform(0.12, 0.35, (len(labels), 1)) * np.sin(phase + 2 * np.pi * tick * rate),
        0.0, 1.0,
    )
    requested = 1.0 - LEVELS[labels, None] * (1.0 - rms)
    requested += rng.normal(0, 0.024, requested.shape)
    return torch.tensor(np.stack([rms, requested], axis=-1), dtype=torch.float32), torch.tensor(labels)


class EnvelopePolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.compare = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 24), nn.ReLU())
        self.choose = nn.Linear(24, len(LEVELS))

    def forward(self, probes: torch.Tensor) -> torch.Tensor:
        return self.choose(self.compare(probes).mean(dim=1))


def run(output: Path) -> dict[str, object]:
    torch.manual_seed(218)
    torch.set_num_threads(1)
    train, labels = examples(12, 1000)
    held, expected = examples(47, 250)
    model = EnvelopePolicy()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
    for _ in range(55):
        for group in torch.randperm(len(train)).split(96):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(train[group]), labels[group])
            loss.backward()
            optimizer.step()

    output.mkdir(parents=True, exist_ok=True)
    path = output / "envelope-depth.onnx"
    torch.onnx.export(
        model.eval(), (held[:1],), str(path), input_names=["envelope_probes"],
        output_names=["depth_scores"], dynamic_axes={"envelope_probes": {0: "batch"}, "depth_scores": {0: "batch"}},
        opset_version=18, dynamo=False,
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    scores = session.run(["depth_scores"], {"envelope_probes": held.numpy()})[0]
    with torch.no_grad():
        np.testing.assert_allclose(scores, model(held).numpy(), rtol=1e-5, atol=2e-5)
    predicted = scores.argmax(axis=1)
    target = expected.numpy()
    accuracy = {str(depth): float((predicted[target == index] == index).mean())
                for index, depth in enumerate(LEVELS)}
    if min(accuracy.values()) < 0.98:
        raise RuntimeError(f"Held-out envelope lesson failed: {accuracy}")
    result = {"held_out": len(held), "accuracy_per_depth": accuracy}
    (output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().output), indent=2))
