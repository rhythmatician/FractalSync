"""Rank CycleBank relationship nominations using independent band evidence."""

import argparse
import json
from collections import deque
from pathlib import Path
from typing import TypedDict

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
import runtime_core as rc
import torch
from torch import nn

from typing import TYPE_CHECKING

if TYPE_CHECKING or __package__:
    from .patchbay_relationship_cyclebank_check import audio
else:
    from patchbay_relationship_cyclebank_check import audio


class Nomination(TypedDict):
    tempos: list[float]
    coefficients: list[int]
    confidence: list[float]
    frequencyResidual: float
    phaseVariance: float


class RatioRanker(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.score = nn.Sequential(nn.Linear(10, 24), nn.Tanh(), nn.Linear(24, 1))

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.score(observations).squeeze(-1)


def clip_examples(
    model: ort.InferenceSession,
    ratio: tuple[int, int],
    base: float,
    carriers: tuple[float, float],
    levels: tuple[float, float],
    separated: bool,
) -> list[tuple[np.ndarray, np.ndarray]]:
    rate = rc.SAMPLE_RATE
    tempos = (base, base * ratio[1] / ratio[0])
    bank, timebase = rc.CycleBank({}), rc.AnalysisTimebase()
    window: deque[list[float]] = deque(maxlen=int(np.ceil(4 * rate / rc.HOP_LENGTH)))
    waveform = audio(rate, 14, carriers, levels, tempos)
    result = []
    for start in range(0, len(waveform), rate):
        for tick in timebase.ingest(waveform[start:start + rate], rate, start):
            bank.observe_tick(tick)
            window.append(tick["bandEnvelopes"])
            if tick["timeSeconds"] < 10 or tick["sampleIndex"] // rc.HOP_LENGTH % 12:
                continue
            candidates: list[Nomination] = json.loads(bank.patchbay_relationship_candidates_json())
            observations = [rc.patchbay_attack_band_evidence(list(window), row["tempos"])
                            for row in candidates]
            supported = [(row, evidence) for row, evidence in zip(candidates, observations, strict=True)
                         if evidence is not None]
            if not supported:
                continue
            bands = np.array([evidence for _, evidence in supported], dtype=np.float32)
            scores = model.run(["binding_scores"], {"band_evidence": bands})[0]
            features, labels = [], []
            for (row, _), evidence, scores_row in zip(supported, bands, scores, strict=True):
                packed = rc.patchbay_relationship_rank_input(
                    row["confidence"], row["frequencyResidual"], row["phaseVariance"],
                    row["coefficients"], evidence.tolist(), scores_row.tolist(),
                )
                if packed is None:
                    raise RuntimeError("Invalid relationship ranking input")
                _, inputs = packed
                features.append(inputs)
                labels.append(separated and row["coefficients"] == list(reversed(ratio)) and
                              all(abs(x - y) < 0.12 for x, y in zip(row["tempos"], tempos, strict=True)))
            result.append((np.asarray(features, dtype=np.float32), np.asarray(labels)))
    return result


def run(band_model: Path, output: Path) -> dict[str, object]:
    torch.manual_seed(65)
    torch.set_num_threads(1)
    model = ort.InferenceSession(str(band_model), providers=["CPUExecutionProvider"])
    train_clips = [
        ((3, 4), 1.50, (117, 573), (0.47, 0.26), True),
        ((2, 3), 1.34, (236, 942), (0.28, 0.48), True),
        ((4, 5), 1.58, (581, 159), (0.40, 0.31), True),
        ((3, 4), 1.50, (117, 131), (0.47, 0.26), False),
        ((2, 3), 1.29, (232, 273), (0.40, 0.35), False),
    ]
    held_clips = [
        ((3, 5), 1.20, (129, 611), (0.43, 0.30), True),
        ((5, 7), 1.50, (1013, 149), (0.29, 0.44), True),
        ((3, 5), 1.20, (128, 142), (0.43, 0.30), False),
    ]
    train = [group for clip in train_clips for group in clip_examples(model, *clip)]
    held = [clip_examples(model, *clip) for clip in held_clips]
    data = torch.from_numpy(np.concatenate([observations for observations, _ in train]))
    labels = torch.from_numpy(np.concatenate([labels for _, labels in train])).float()
    network = RatioRanker()
    optimizer = torch.optim.Adam(network.parameters(), lr=0.009)
    positive_weight = (1 - labels.mean()) / labels.mean()
    for _ in range(160):
        optimizer.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(network(data), labels, pos_weight=positive_weight)
        loss.backward()
        optimizer.step()

    output.mkdir(parents=True, exist_ok=True)
    path = output / "ratio-selection.onnx"
    torch.onnx.export(network.eval(), (data[:2],), str(path), input_names=["candidates"],
                      output_names=["logits"], dynamic_axes={"candidates": {0: "count"}, "logits": {0: "count"}},
                      opset_version=18, dynamo=False)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        np.testing.assert_allclose(session.run(["logits"], {"candidates": data.numpy()})[0],
                                   network(data).numpy(), atol=1e-4)
    report = []
    for clip, groups in zip(held_clips, held, strict=True):
        nominated = bound = correct = 0
        for observations, truth in groups:
            scores = session.run(["logits"], {"candidates": observations})[0]
            best = int(scores.argmax())
            nominated += int(truth.any())
            bound += int(scores[best] > 0)
            correct += int(scores[best] > 0 and truth[best])
        report.append({"ratio": clip[0], "separated": clip[-1], "windows": len(groups),
                       "nominated": nominated, "bound": bound, "correct": correct})
    result = {"training_windows": len(train), "training_positives": int(labels.sum()), "held_replays": report}
    (output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--band-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.band_model, args.output), indent=2))
