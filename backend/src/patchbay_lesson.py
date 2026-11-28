"""Supervised calibration of held gains on synthetic, known-source windows."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
import runtime_core
import torch
from torch import nn


def examples(seed: int, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    windows = []
    labels = []
    for active in product((0, 1), repeat=2):
        for _ in range(count):
            phase = rng.uniform(0, 2 * np.pi, (2, 1))
            frequency = rng.uniform(0.18, 0.38, (2, 1))
            amplitude = np.asarray(active)[:, None] * rng.uniform(0.5, 1.0, (2, 1))
            noise = rng.normal(0.0, 0.035, (2, 32))
            windows.append((amplitude * np.sin(phase + frequency * np.arange(32)) + noise).ravel())
            labels.append(active)
    order = rng.permutation(len(labels))
    return (
        torch.tensor(np.asarray(windows)[order], dtype=torch.float32),
        torch.tensor(np.asarray(labels)[order], dtype=torch.float32),
    )


def route_examples(seed: int, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Two requested effect samples per source, at quarter-cycle offsets."""
    rng = np.random.default_rng(seed)
    rotating = np.repeat([False, True], count)
    phase = rng.uniform(0.0, 2 * np.pi, (2 * count, 2))
    amplitude = rng.uniform(0.35, 1.0, (2 * count, 2))
    along = amplitude * np.cos(phase)
    across = amplitude * np.sin(phase) * rotating[:, None]
    # Request each source in isolation to avoid confusing cancellation with a mute.
    probes = np.stack((along, across, amplitude * -np.sin(phase),
                       amplitude * np.cos(phase) * rotating[:, None]), axis=-1)
    probes += rng.normal(0.0, 0.025, probes.shape)
    order = rng.permutation(len(rotating))
    return (
        torch.tensor(probes[order].reshape(-1, 8), dtype=torch.float32),
        torch.tensor(rotating[order, None], dtype=torch.float32),
    )


def train_routing(output: Path, gains: list[float]) -> dict[str, float]:
    """Fit geometry selection while preserving the separately trained source gains."""
    x, target = route_examples(84, 512)
    held, expected = route_examples(193, 200)
    model = nn.Sequential(nn.Linear(8, 24), nn.ReLU(), nn.Linear(24, 1), nn.Sigmoid())
    optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
    for _ in range(40):
        for indices in torch.randperm(len(x)).split(64):
            optimizer.zero_grad()
            loss = nn.functional.binary_cross_entropy(model(x[indices]), target[indices])
            loss.backward()
            optimizer.step()
    model.eval()
    path = output / "geometry-routing.onnx"
    torch.onnx.export(
        model, (held[:1],), str(path), input_names=["requested_effect_probes"],
        output_names=["rotate"], dynamic_axes={
            "requested_effect_probes": {0: "batch"}, "rotate": {0: "batch"},
        }, opset_version=18, dynamo=False,
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    probabilities = session.run(["rotate"], {"requested_effect_probes": held.numpy()})[0]
    with torch.no_grad():
        np.testing.assert_allclose(probabilities, model(held).numpy(), atol=1e-6)
    labels = expected.numpy().ravel()
    correct = (probabilities.ravel() >= 0.5) == labels
    scores = dict(zip(("distinct", "rotating"), (float(correct[labels == k].mean()) for k in (0, 1))))
    if min(scores.values()) < 0.98:
        raise RuntimeError(f"Held-out routing did not pass: {scores}")
    replays = []
    for label in (0, 1):
        index = int(np.flatnonzero(labels == label)[0])
        rotating = bool(probabilities[index, 0] >= 0.5)
        position = [-0.7569, 0.1439]
        steps = []
        for tick in range(48):
            angle = 2 * np.pi * tick / 48
            vectors = [
                [float(0.0005 * np.cos(order * angle)), float(0.0005 * np.sin(order * angle))]
                for order in (3, 4)
            ]
            if rotating:
                wire = runtime_core.patchbay_tutorial_rotating_step_json(
                    position[0], position[1], vectors, gains, 0.15, 0.005,
                )
            else:
                wire = runtime_core.patchbay_tutorial_step_json(
                    position[0], position[1], [vector[0] for vector in vectors], gains, 0.15, 0.005,
                )
            step = json.loads(wire)
            if step is None or step["measured"] is None or step["command"]["limited"]:
                raise RuntimeError(f"Routing replay was unavailable or limited at step {tick}")
            np.testing.assert_allclose(
                step["measured"], step["command"]["requested"], atol=1e-7,
            )
            steps.append({"position": position, "phase_vectors": vectors, **step})
            position = step["end"]
        replays.append({"rotate": rotating, "gains": gains, "steps": steps})
    (output / "routing-replay.json").write_text(json.dumps(replays, indent=2), encoding="utf-8")
    return scores


class FixedBindingInference(nn.Module):
    """Use the learned activity decision to mute inactive bindings exactly."""

    def __init__(self, classifier: nn.Module) -> None:
        super().__init__()
        self.classifier = classifier

    def forward(self, source_windows: torch.Tensor) -> torch.Tensor:
        activity = self.classifier(source_windows)
        return torch.where(activity >= 0.5, activity, torch.zeros_like(activity))


def run(output: Path) -> dict[str, object]:
    torch.manual_seed(174)
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    train_x, train_y = examples(10, 256)
    held_x, held_y = examples(42, 100)
    model = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 2), nn.Sigmoid())
    optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
    with torch.no_grad():
        before = float(((model(held_x) >= 0.5) == held_y).all(dim=1).float().mean())
    for _ in range(40):
        for indices in torch.randperm(len(train_x)).split(64):
            optimizer.zero_grad()
            loss = nn.functional.binary_cross_entropy(model(train_x[indices]), train_y[indices])
            loss.backward()
            optimizer.step()

    model.eval()
    inference = FixedBindingInference(model).eval()
    path = output / "fixed-bindings.onnx"
    torch.onnx.export(
        inference, (held_x[:1],), str(path), input_names=["source_windows"],
        output_names=["gains"], dynamic_axes={"source_windows": {0: "batch"}, "gains": {0: "batch"}},
        opset_version=18, dynamo=False,
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    gains = session.run(["gains"], {"source_windows": held_x.numpy()})[0]
    with torch.no_grad():
        np.testing.assert_allclose(gains, inference(held_x).numpy(), atol=1e-6)
    labels = held_y.numpy().astype(bool)
    np.testing.assert_array_equal(gains[~labels], 0.0)
    diagnostics = {}
    for scale, turn in product((0, 1), repeat=2):
        mask = (labels == [scale, turn]).all(axis=1)
        correct = float(((gains[mask] >= 0.5) == labels[mask]).all(axis=1).mean())
        if correct < 0.98:
            raise RuntimeError(f"Held-out pass rate {correct:.3f} for {(scale, turn)}")
        diagnostics[f"{scale}{turn}"] = correct
    error = float(np.max(np.abs(gains - labels)))
    if error > 0.08:
        raise RuntimeError(f"Held gains miss tolerance by {error:.4f}")

    # Freeze the predicted gains over each passage and advance the Rust reference.
    replay = []
    max_step_error = 0.0
    # Keep this lesson's requested effect amplitudes within the reference
    # speed budget. Saturation behavior is covered separately in Rust.
    effect_amplitude = 0.00075
    max_speed = 0.15
    dt = 0.005
    for scale, turn in product((0, 1), repeat=2):
        case = np.flatnonzero((labels == [scale, turn]).all(axis=1))[0]
        window = gains[case].tolist()
        passage = []
        position = [-0.7569, 0.1439]
        for tick in range(48):
            phase = 2 * np.pi * tick / 48
            phases = [float(effect_amplitude * np.cos(order * phase)) for order in (3, 4)]
            step = json.loads(runtime_core.patchbay_tutorial_step_json(
                position[0], position[1], phases, window, max_speed, dt,
            ))
            if step is None or step["measured"] is None:
                raise RuntimeError(f"Reference left resolved geometry at tick {tick}")
            result = step["command"]
            requested = np.asarray(result["requested"])
            np.testing.assert_allclose(requested, np.asarray(phases) * window, atol=1e-12)
            if result["limited"] or np.linalg.norm(result["velocity"]) > max_speed + 1e-12:
                raise RuntimeError("Reference replay saturated in the isolation lesson")
            if max((abs(rate) for rate, enabled in zip(requested, (scale, turn)) if not enabled), default=0.0) > 0.08 * effect_amplitude:
                raise RuntimeError("Reference replay leaked into a muted binding")
            step_error = np.linalg.norm(np.asarray(step["measured"]) - result["achievable"])
            max_step_error = max(max_step_error, float(step_error))
            passage.append({"position": position, "phases": phases, **step})
            position = step["end"]
        replay.append({"active": [scale, turn], "gains": window, "samples": passage})
    if max_step_error > 0.00001:
        raise RuntimeError(f"Measured motion differs from the reference rate by {max_step_error:.6g}")
    report: dict[str, object] = {
        "held_out_before_training": before,
        "held_out_per_binding": diagnostics,
        "max_held_out_gain_error": error,
        "execution": "Rust moving kinematic reference",
        "max_measured_step_rate_error": max_step_error,
        "reference": {"max_speed": max_speed, "dt": dt, "effect_amplitude": effect_amplitude},
        "replay": replay,
        "held_out_geometry_routing": train_routing(
            output, gains[np.flatnonzero(labels.all(axis=1))[0]].tolist(),
        ),
    }
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {key: value for key, value in report.items() if key != "replay"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().output), indent=2))
