"""Learn relationship deformation depth, including when to leave it unchanged."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
import torch
from torch import nn


DEPTHS = np.linspace(0.0, 1.0, 5)
ABSTAIN = len(DEPTHS)


class RelationshipDepthPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.probe = nn.Sequential(nn.Linear(2, 48), nn.ReLU(), nn.Linear(48, 32), nn.ReLU())
        self.select = nn.Sequential(nn.Linear(32, 24), nn.ReLU(), nn.Linear(24, len(DEPTHS) + 1))

    def forward(self, probes: torch.Tensor) -> torch.Tensor:
        return self.select(self.probe(probes).mean(dim=1))


def examples(seed: int, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    labels = np.arange(count) % len(DEPTHS)
    ticks = np.arange(16) / 15
    start = rng.uniform(-0.2, 0.68, (count, 1))
    length = rng.uniform(0.24, 0.95, (count, 1))
    progress = np.clip((ticks - start) / length, 0.0, 1.0)
    deviation = rng.uniform(0.6, 1.0, (count, 1)) * np.sin(np.pi * progress) ** 2
    ambiguous = np.arange(count) % 4 == 0
    deviation[ambiguous] *= rng.uniform(0, 0.035, (int(ambiguous.sum()), 1))
    desired = np.clip(
        1 - deviation * DEPTHS[labels, None] + rng.normal(0.0, 0.012, deviation.shape),
        0.0, 1.0,
    )
    labels[ambiguous] = ABSTAIN
    return torch.tensor(np.stack([deviation, desired], axis=-1), dtype=torch.float32), torch.tensor(labels)


def replay_probes(path: Path, previous_depth: float) -> torch.Tensor:
    trace = np.asarray(json.loads(path.read_text(encoding="utf8"))["relationshipTrace"])
    windows = [(30.0, 38.0), (33.0, 35.5), (30.0, 33.0)]
    probes: list[np.ndarray] = []
    for start, end in windows:
        series = trace[(trace[:, 0] >= start) & (trace[:, 0] < end), 1]
        sampled = series[np.linspace(0, len(series) - 1, 16, dtype=int)]
        deviation = np.clip((1.0 - sampled) / previous_depth, 0, 1)
        probes.extend(np.column_stack([deviation, 1.0 - depth * deviation]) for depth in DEPTHS)
    return torch.tensor(np.asarray(probes), dtype=torch.float32)


def run(output: Path, replay: Path, previous_depth: float) -> dict[str, object]:
    torch.manual_seed(318)
    torch.set_num_threads(1)
    train, labels = examples(812, 6000)
    held, expected = examples(901, 1000)
    model = RelationshipDepthPolicy()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    for _ in range(60):
        for batch in torch.randperm(len(train)).split(128):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(train[batch]), labels[batch])
            loss.backward()
            optimizer.step()

    output.mkdir(parents=True, exist_ok=True)
    path = output / "relationship-depth.onnx"
    torch.onnx.export(
        model.eval(), (held[:2],), str(path), input_names=["relationship_probes"], output_names=["scores"],
        dynamic_axes={"relationship_probes": {0: "batch"}, "scores": {0: "batch"}},
        opset_version=18, dynamo=False,
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    probes = torch.cat((held, replay_probes(replay, previous_depth)))
    scores = session.run(["scores"], {"relationship_probes": probes.numpy()})[0]
    with torch.no_grad():
        np.testing.assert_allclose(scores, model(probes).numpy(), rtol=1e-5, atol=1e-4)
    expected_labels = expected.numpy()
    predicted = scores[:len(held)].argmax(axis=1)
    accuracy = float(np.mean(predicted == expected_labels))
    abstains = float(np.mean(predicted[expected_labels == ABSTAIN] == ABSTAIN))
    selections = scores[len(held):].argmax(axis=1).reshape(3, len(DEPTHS))
    result = {"held_examples": len(held), "accuracy": accuracy, "weak_evidence_abstention": abstains,
              "live_trace": {name: [None if index == ABSTAIN else float(DEPTHS[index]) for index in row]
                             for name, row in zip(("full", "drift", "locked"), selections, strict=True)}}
    (output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    if accuracy < 0.97 or abstains < 0.99 or not np.array_equal(
        selections, [list(range(len(DEPTHS))), list(range(len(DEPTHS))), [ABSTAIN] * len(DEPTHS)],
    ):
        raise RuntimeError(f"Relationship depth lesson failed: {result}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--previous-depth", type=float, default=0.8)
    args = parser.parse_args()
    if not 0.0 < args.previous_depth <= 1.0:
        parser.error("--previous-depth must be in (0, 1]")
    print(json.dumps(run(args.output, args.replay, args.previous_depth), indent=2))
