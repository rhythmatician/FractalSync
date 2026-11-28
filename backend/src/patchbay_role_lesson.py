"""Teach role continuity on randomized simulated CycleBank candidate sets."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
import torch
from torch import nn


class RolePolicy(nn.Module):
    """Candidate scores travel with their candidates when input order changes."""

    def __init__(self) -> None:
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 24), nn.ReLU())
        self.choose = nn.Sequential(nn.Linear(48, 24), nn.ReLU(), nn.Linear(24, 1))
        self.abstain = nn.Sequential(nn.Linear(24, 24), nn.ReLU(), nn.Linear(24, 1))

    def forward(self, candidates: torch.Tensor) -> torch.Tensor:
        local = self.encode(candidates)
        pooled = local.sum(dim=1, keepdim=True)
        scores = self.choose(torch.cat((local, pooled.expand_as(local)), dim=-1)).squeeze(-1)
        return torch.cat((scores, self.abstain(pooled.squeeze(1))), dim=1)


def fixtures(seed: int, count: int) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    rng = np.random.default_rng(seed)
    rows = []
    labels = []
    classes = []
    for kind in ("hold", "replace", "missing", "ambiguous"):
        for _ in range(count):
            # Fields: confidence, absolute frequency residual in Hz,
            # circular phase residual in radians, and current-ID match.
            distractors = np.column_stack((
                rng.uniform(0.65, 1.0, 3),
                rng.uniform(0.15, 0.45, 3),
                rng.uniform(0.75, 3.1, 3),
                np.zeros(3),
            ))
            for index in range(1 if kind in ("hold", "replace") else 2 if kind == "ambiguous" else 0):
                distractors[index] = [rng.uniform(0.81, 1.0), rng.uniform(0, 0.055),
                                       rng.uniform(0, 0.38), float(kind == "hold")]
            if kind == "hold":
                # A plausible alternate must not draw an existing binding away.
                distractors[1] = [rng.uniform(0.81, 1.0), rng.uniform(0, 0.055),
                                   rng.uniform(0, 0.38), 0]
            permutation = rng.permutation(3)
            rows.append(distractors[permutation])
            labels.append(int(np.flatnonzero(permutation == 0)[0]) if kind in ("hold", "replace") else 3)
            classes.append(kind)
    return torch.tensor(np.asarray(rows), dtype=torch.float32), torch.tensor(labels), np.asarray(classes)


def run(output: Path) -> None:
    torch.manual_seed(197)
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    train, labels, _ = fixtures(18, 1000)
    held, expected, classes = fixtures(91, 250)
    model = RolePolicy()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    for _ in range(32):
        for batch in torch.randperm(len(train)).split(128):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(train[batch]), labels[batch])
            loss.backward()
            optimizer.step()
    model.eval()
    path = output / "role-continuity.onnx"
    torch.onnx.export(
        model, (held[:1],), str(path), input_names=["candidates"], output_names=["decisions"],
        dynamic_axes={"candidates": {0: "batch"}, "decisions": {0: "batch"}},
        opset_version=18, dynamo=False,
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    logits = session.run(["decisions"], {"candidates": held.numpy()})[0]
    with torch.no_grad():
        np.testing.assert_allclose(logits, model(held).numpy(), rtol=1e-5, atol=2e-5)
    selected = logits.argmax(axis=1)
    accuracy = {
        kind: float((selected[classes == kind] == expected.numpy()[classes == kind]).mean())
        for kind in np.unique(classes)
    }
    if min(accuracy.values()) < 0.98:
        raise RuntimeError(f"Role lesson has not passed on held-out fixtures: {accuracy}")
    permutation = [2, 0, 1]
    permuted = session.run(["decisions"], {"candidates": held[:, permutation].numpy()})[0]
    np.testing.assert_allclose(permuted, logits[:, permutation + [3]], rtol=1e-5, atol=2e-5)
    result = {"held_out": len(held), "accuracy_by_case": accuracy, "scope": "synthetic role candidates"}
    (output / "roles-report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
