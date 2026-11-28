"""Train the Player to bind two nominated tempo roles or leave them unbound."""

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
    from .patchbay_relationship_cyclebank_check import audio
else:
    from patchbay_relationship_cyclebank_check import audio


UNBOUND = 36
TEMPOS = (1.5, 2.0)
TRAIN_RATIOS = ((2, 3), (3, 4), (4, 5))
HELD_RATIOS = ((3, 5), (4, 7), (5, 7))


class BandPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.role_score = nn.Sequential(nn.Linear(3, 24), nn.Tanh(), nn.Linear(24, 2))
        self.unbound_score = nn.Parameter(torch.zeros(1))
        self.register_buffer("same_band_penalty", torch.eye(6) * -1e4)

    def forward(self, evidence: torch.Tensor) -> torch.Tensor:
        roles = self.role_score(evidence)
        pairs = roles[:, :, 0, None] + roles[:, None, :, 1] + self.same_band_penalty
        return torch.cat((pairs.flatten(1), self.unbound_score.expand(evidence.shape[0], 1)), dim=1)


def examples(
    seed: int, count: int, ratios: tuple[tuple[int, int], ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    dt = runtime_core.HOP_LENGTH / runtime_core.SAMPLE_RATE
    time = np.arange(int(np.ceil(4 / dt))) * dt
    inputs: list[list[list[float]]] = []
    labels: list[int] = []
    for index in range(count):
        first, second = rng.choice(6, size=2, replace=False)
        form = index % 4
        if form == 2:
            second = first
        ratio = np.array(ratios[(index // 4) % len(ratios)])
        nominated = ratio / ratio[0] * rng.uniform(0.95, 1.85)
        if rng.random() < 0.5:
            nominated = nominated[::-1]
        tempos = nominated + rng.uniform(-0.04, 0.04, size=2)
        bands = rng.uniform(0.01, 0.12, (len(time), 6))
        for role, band in enumerate((first, second)):
            if form == 3 and role == 1:
                break
            phase = np.remainder(time * tempos[role] + rng.random(), 1)
            pulse = np.exp(-phase / rng.uniform(0.10, 0.24))
            pulse *= np.minimum(phase / 0.07, 1) * rng.uniform(0.45, 1.25)
            bands[:, band] += pulse
            # Energy can leak into adjacent bands, even for a single source.
            bands[:, (band + 1) % 6] += rng.uniform(0, 0.17) * pulse
        observation = runtime_core.patchbay_attack_band_evidence(bands.tolist(), nominated.tolist())
        if observation is None:
            raise RuntimeError("Synthetic training window has no band variation")
        inputs.append(observation)
        labels.append(int(first * 6 + second) if form < 2 else UNBOUND)
    return torch.tensor(inputs, dtype=torch.float32), torch.tensor(labels)


def pcm_evidence(
    carriers: tuple[float, float], levels: tuple[float, float], tempos: tuple[float, float] = TEMPOS,
) -> list[list[float]]:
    rate = runtime_core.SAMPLE_RATE
    waveform = audio(rate, 5, carriers, levels, tempos)
    timebase = runtime_core.AnalysisTimebase()
    ticks = [tick for start in range(0, len(waveform), rate)
             for tick in timebase.ingest(waveform[start:start + rate], rate, start)]
    observation = runtime_core.patchbay_attack_band_evidence(
        [tick["bandEnvelopes"] for tick in ticks], tempos,
    )
    if observation is None:
        raise RuntimeError("PCM replay has no band variation")
    return observation


def run(output: Path) -> dict[str, object]:
    torch.manual_seed(73)
    torch.set_num_threads(1)
    train, labels = examples(51, 4800, TRAIN_RATIOS)
    held, expected = examples(95, 1200, HELD_RATIOS)
    model = BandPolicy()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.012)
    for _ in range(45):
        for batch in torch.randperm(len(train)).split(128):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(train[batch]), labels[batch])
            loss.backward()
            optimizer.step()

    pcm = torch.tensor([
        pcm_evidence((117, 573), (0.47, 0.26)),
        pcm_evidence((947, 151), (0.24, 0.48)),
        pcm_evidence((117, 131), (0.47, 0.26)),
        pcm_evidence((129, 611), (0.43, 0.30), (1.2, 2.0)),
        pcm_evidence((1013, 149), (0.29, 0.44), (2.1, 1.5)),
    ], dtype=torch.float32)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "attack-band-selection.onnx"
    torch.onnx.export(
        model.eval(), (held[:1],), str(path), input_names=["band_evidence"],
        output_names=["binding_scores"], dynamic_axes={"band_evidence": {0: "batch"},
                                                      "binding_scores": {0: "batch"}},
        opset_version=18, dynamo=False,
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    source = torch.cat((held, pcm))
    scores = session.run(["binding_scores"], {"band_evidence": source.numpy()})[0]
    with torch.no_grad():
        np.testing.assert_allclose(scores, model(source).numpy(), atol=0.002)
    trained = scores[:len(held)].argmax(axis=1)
    selected = scores[len(held):].argmax(axis=1)
    accuracy = float(np.mean(trained == expected.numpy()))
    pcm_bindings = [None if index == UNBOUND else list(divmod(int(index), 6)) for index in selected]
    expected_labels = expected.numpy()
    per_ratio = {}
    for index, (first, second) in enumerate(HELD_RATIOS):
        rows = (np.arange(len(held)) // 4) % len(HELD_RATIOS) == index
        per_ratio[f"{first}:{second}"] = float(np.mean(trained[rows] == expected_labels[rows]))
    result = {"held_examples": len(held), "held_accuracy": accuracy,
              "held_ratio_accuracy": per_ratio, "pcm_bindings": pcm_bindings}
    (output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    if min(per_ratio.values()) < 0.95 or pcm_bindings != [[0, 2], [3, 0], None, [0, 2], [3, 0]]:
        raise RuntimeError(f"Band selection lesson failed: {result}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().output), indent=2))
