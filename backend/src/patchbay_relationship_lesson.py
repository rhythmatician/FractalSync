"""Learn which observed relationship matches a requested shape history."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
import torch
from torch import nn


def examples(seed: int, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    time = np.linspace(0, 1, 32)
    starts = rng.uniform(0.05, 0.6, (count, 1))
    widths = rng.uniform(0.14, 0.32, (count, 1))
    shift = rng.choice([-1, 1], (count, 1)) * rng.uniform(0.12, 0.25, (count, 1))

    def history(start: np.ndarray) -> np.ndarray:
        progress = np.clip((time - start) / widths, 0, 1)
        return np.sin(np.pi * progress) ** 2

    truth = history(starts)
    other = history(starts + shift)
    labels = rng.integers(0, 2, size=count)
    candidates = np.where(labels[:, None, None] == 0,
                          np.stack([truth, other], axis=1), np.stack([other, truth], axis=1))
    target = truth + rng.normal(0, 0.04, truth.shape)
    candidates += rng.normal(0, 0.04, candidates.shape)
    inputs = np.stack([candidates, np.broadcast_to(target[:, None, :], candidates.shape)], axis=-1)
    return torch.tensor(inputs, dtype=torch.float32), torch.tensor(labels)


class RelationshipSelector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.compare = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        # Share the scoring function so swapping candidates swaps their scores.
        return self.compare(history).mean(dim=2).squeeze(-1)


def run(output: Path, replay_path: Path) -> dict[str, float | int]:
    torch.manual_seed(94)
    torch.set_num_threads(1)
    train, labels = examples(10, 2400)
    held, expected = examples(56, 800)
    model = RelationshipSelector()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.008)
    for _ in range(35):
        for indices in torch.randperm(len(train)).split(96):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(train[indices]), labels[indices])
            loss.backward()
            optimizer.step()

    output.mkdir(parents=True, exist_ok=True)
    onnx_path = output / "relationship-selection.onnx"
    torch.onnx.export(
        model.eval(), (held[:1],), str(onnx_path), input_names=["history"],
        output_names=["scores"], dynamic_axes={"history": {0: "batch"}, "scores": {0: "batch"}},
        opset_version=18, dynamo=False,
    )
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    scores = session.run(["scores"], {"history": held.numpy()})[0]
    with torch.no_grad():
        np.testing.assert_allclose(scores, model(held).numpy(), atol=1e-5)
    swapped = session.run(["scores"], {"history": held.flip(1).numpy()})[0]
    np.testing.assert_allclose(swapped, scores[:, ::-1], atol=1e-5)
    accuracy = float(np.mean(scores.argmax(axis=1) == expected.numpy()))
    if accuracy < 0.99:
        raise RuntimeError(f"Held-out selection accuracy {accuracy:.3f}")

    # Compare bounded Physics histories using a causal window ending in the
    # first drift. Use the configured phase source as the teacher for this lesson.
    passage = json.loads(replay_path.read_text(encoding="utf8"))
    sampled_ticks = np.linspace(0, 599, 32, dtype=int)
    deviations = []
    for row in passage["replay"]:
        deviations.append([(1 - row["samples"][tick]["flattening"]) / 0.8 for tick in sampled_ticks])
    candidates = np.array(deviations)
    probe = np.stack([candidates, np.broadcast_to(candidates[0], candidates.shape)], axis=-1)
    decision = session.run(["scores"], {"history": probe[None].astype(np.float32)})[0]
    if int(decision.argmax(axis=1)[0]) != 0:
        raise RuntimeError(f"Relationship lesson selected the delayed source: {decision}")
    reversed_decision = session.run(["scores"], {"history": probe[None, ::-1].astype(np.float32)})[0]
    if int(reversed_decision.argmax(axis=1)[0]) != 1:
        raise RuntimeError(f"Relationship lesson depends on candidate order: {reversed_decision}")
    result = {"held_out_examples": len(held), "accuracy": accuracy, "passage_selected": 0}
    (output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.replay), indent=2))
