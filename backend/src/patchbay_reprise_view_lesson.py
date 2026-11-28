"""Teach a restrained zoom variation on a recognized reprise."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
import torch
from torch import nn


def examples(seed: int, count: int, *, deadband: float = 0.12, slope: float = 0.24) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    log_ratio = rng.uniform(-1.0, 1.0, count)
    # Lesson convention: a quieter return can come closer and a louder
    # return can open out. Near the original level, hold the remembered view.
    magnitude = np.maximum(np.abs(log_ratio) - deadband, 0.0)
    desired = -np.sign(log_ratio) * np.minimum(magnitude * slope, 0.16)
    return (torch.tensor(log_ratio[:, None], dtype=torch.float32),
            torch.tensor(desired[:, None], dtype=torch.float32))


class RepriseViewPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.deadband = nn.Parameter(torch.tensor(0.20))
        self.log_slope = nn.Parameter(torch.tensor(-1.8))

    def forward(self, log_level_ratio: torch.Tensor) -> torch.Tensor:
        ramp = (log_level_ratio.abs() - self.deadband.abs()).relu()
        return -log_level_ratio.sign() * (ramp * self.log_slope.exp()).clamp(max=0.16)


class ReprisePalettePolicy(nn.Module):
    def __init__(self, zoom: RepriseViewPolicy, hue: RepriseViewPolicy) -> None:
        super().__init__()
        self.zoom = zoom
        self.hue = hue

    def forward(self, log_level_ratio: torch.Tensor,
                log_centroid_ratio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.zoom(log_level_ratio), -0.5 * self.hue(log_centroid_ratio)


def fit_response(inputs: torch.Tensor, desired: torch.Tensor) -> RepriseViewPolicy:
    model = RepriseViewPolicy()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.015)
    for _ in range(500):
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(model(inputs), desired)
        loss.backward()
        optimizer.step()
    return model


def run(output: Path, *, palette: bool = False) -> dict[str, float | int]:
    torch.set_num_threads(1)
    fit, desired = examples(71, 3000)
    held, expected = examples(218, 1000)
    model = fit_response(fit, desired)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "reprise-view.onnx"
    input_names = ["log_level_ratio"]
    output_names = ["log_zoom_delta"]
    prototype: tuple[torch.Tensor, ...] = (held[:1],)
    exported: nn.Module = model
    # A hundredth of a hue turn produced a readable RGB change in the
    # frozen-render sweep, so the hue lesson uses a narrower deadband.
    fit_centroid, hue_desired = examples(72, 3000, deadband=0.08, slope=0.4)
    centroid, hue_expected = examples(219, 1000, deadband=0.08, slope=0.4)
    hue_policy = None
    if palette:
        input_names.append("log_centroid_ratio")
        output_names.append("hue_delta")
        prototype = (held[:1], centroid[:1])
        hue_policy = fit_response(fit_centroid, hue_desired)
        exported = ReprisePalettePolicy(model, hue_policy)
    torch.onnx.export(
        exported.eval(), prototype, str(path), input_names=input_names,
        output_names=output_names, opset_version=18, dynamo=False,
        dynamic_axes={name: {0: "batch"} for name in input_names + output_names},
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inputs = {"log_level_ratio": held.numpy()}
    if palette:
        inputs["log_centroid_ratio"] = centroid.numpy()
    observed, *hue_outputs = session.run(output_names, inputs)
    with torch.no_grad():
        np.testing.assert_allclose(observed, model(held).numpy(), atol=1e-6)
        if hue_policy is not None:
            np.testing.assert_allclose(hue_outputs[0], -0.5 * hue_policy(centroid).numpy(), atol=1e-6)
            np.testing.assert_allclose(hue_outputs[0], -0.5 * hue_expected.numpy(), atol=0.002)
    error = float(np.abs(observed - expected.numpy()).max())
    reference_cases = np.log(np.array([[0.68], [1.0], [1 / 0.68]], dtype=np.float32))
    inputs = {"log_level_ratio": reference_cases}
    if palette:
        inputs["log_centroid_ratio"] = reference_cases
    zoom, *hue_cases = session.run(output_names, inputs)
    quieter, same, louder = zoom[:, 0]
    if error >= 0.002 or not (quieter > 0.05 and same == 0.0 and louder < -0.05):
        raise RuntimeError(f"Reprise view lesson failed with maximum error {error}")
    result = {"held_examples": len(held), "max_log_zoom_error": error,
              "quieter_zoom_factor": float(np.exp(quieter)), "unchanged_zoom_factor": float(np.exp(same)),
              "louder_zoom_factor": float(np.exp(louder))}
    if palette:
        low, neutral, high = hue_cases[0][:, 0]
        if not (low < -0.025 and neutral == 0 and high > 0.025):
            raise RuntimeError("Reprise palette failed to preserve its neutral hue")
        result.update(darker_hue_delta=float(low), unchanged_hue_delta=float(neutral),
                      brighter_hue_delta=float(high))
    (output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--palette", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.output, palette=args.palette), indent=2))
