"""Predict rendered camera-turn change from a low-resolution preview score."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from typing import TypedDict

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
from PIL import Image
import torch
from torch import nn


class RenderSweep(TypedDict):
    site: int
    zoom: int
    angles: list[float]
    changes: list[float]
    sensitivity: float


SITES = ((-0.7569, 0.1439), (-0.8, 0.156), (-0.1, 0.65), (-1.25, 0.04),
         (0.0, 0.0), (0.005, 0.004), (-0.04, 0.03), (-0.12, 0.12))
ZOOMS = (0.75, 1.599, 3.2)
ANGLES = (0.0, 0.001, 0.0025, 0.005, 0.01, 0.02)


def capture_sweep(output: Path) -> None:
    from runtime_core import camera_turn_sensitivity

    root = Path(__file__).resolve().parents[2]
    with TemporaryDirectory() as scratch:
        work = Path(scratch)
        request = work / "views.json"
        frames = work / "frames"
        views = [
            dict(label=f"s{s}-z{z}-d{a}", seed=seed, view=[zoom, angle, 0.9704])
            for s, seed in enumerate(SITES)
            for z, zoom in enumerate(ZOOMS)
            for a, angle in enumerate(ANGLES)
        ]
        request.write_text(json.dumps({"views": views}), encoding="utf8")
        subprocess.run(
            ["node", str(root / "frontend/scripts/capture_patchbay_replay.mjs"),
             str(request), str(frames)],
            cwd=root, check=True,
        )
        rows: list[RenderSweep] = []
        for site in range(len(SITES)):
            for zoom in range(len(ZOOMS)):
                def load(angle_index: int) -> Image.Image:
                    name = f"s{site}-z{zoom}-d{angle_index}-000.png"
                    with Image.open(frames / name) as frame:
                        return frame.convert("RGBA").crop((40, 40, 360, 360))

                reference = load(0)
                preview = reference.resize((64, 64), Image.Resampling.BOX)
                sensitivity = camera_turn_sensitivity(list(preview.tobytes()), 64)
                if sensitivity is None:
                    raise ValueError("Invalid camera preview")
                pixels = np.asarray(reference.convert("RGB"), dtype=np.float32)
                changes = [
                    float(np.abs(np.asarray(load(a).convert("RGB"), dtype=np.float32) - pixels).mean())
                    for a in range(1, len(ANGLES))
                ]
                rows.append({
                    "site": site, "zoom": zoom, "angles": list(ANGLES[1:]),
                    "changes": changes, "sensitivity": sensitivity,
                })
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=2), encoding="utf8")


class CameraTurnResponse(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.log_gain = nn.Parameter(torch.tensor(0.0))
        self.log_powers = nn.Parameter(torch.zeros(2))

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        # Positive exponents keep the predicted response monotone in both inputs.
        values = (observations * observations.new_tensor([0.01, 100.0])).clamp_min(0)
        return (values ** self.log_powers.exp()).prod(dim=1) * self.log_gain.exp()


def inputs(row: RenderSweep) -> np.ndarray:
    return np.column_stack((
        np.full(len(row["angles"]), row["sensitivity"]), row["angles"],
    )).astype(np.float32)


def run(input_path: Path, output: Path, held_sites: set[int]) -> dict[str, object]:
    rows: list[RenderSweep] = json.loads(input_path.read_text(encoding="utf8"))
    train = [row for row in rows if row["site"] not in held_sites]
    held = [row for row in rows if row["site"] in held_sites]
    if not train or {row["site"] for row in held} != held_sites:
        raise ValueError("Expected training and held-out render sweeps")
    x = torch.from_numpy(np.concatenate([inputs(row) for row in train]))
    y = torch.tensor([change for row in train for change in row["changes"]], dtype=torch.float32)
    model = CameraTurnResponse()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.025)
    for _ in range(700):
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(model(x).log1p(), y.log1p())
        loss.backward()
        optimizer.step()

    output.mkdir(parents=True, exist_ok=True)
    path = output / "camera-turn-response.onnx"
    torch.onnx.export(
        model.eval(), (x[:2],), str(path), input_names=["camera_turn_observations"],
        output_names=["rgb_change"], opset_version=18, dynamo=False,
        dynamic_axes={"camera_turn_observations": {0: "case"}, "rgb_change": {0: "case"}},
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    checks = []
    for row in held:
        observations = inputs(row)
        predicted = session.run(["rgb_change"], {"camera_turn_observations": observations})[0]
        with torch.no_grad():
            np.testing.assert_allclose(predicted, model(torch.from_numpy(observations)).numpy(), atol=2e-5)
        changed = np.asarray(row["changes"])
        # This target measures image difference in 8-bit RGB, without a human visibility claim.
        for target in (1.5, 3.0, 6.0):
            chosen = next((i for i, value in enumerate(predicted) if value >= target), None)
            measured = 0.0 if chosen is None else float(changed[chosen])
            checks.append({
                "site": row["site"], "zoom": row["zoom"], "target_rgb_change": target,
                "angle": 0.0 if chosen is None else row["angles"][chosen],
                "observed_rgb_change": measured,
                "oracle_can_reach": bool(changed.max() >= target),
            })
    result = {"held_views": len(held), "checks": checks}
    (output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--capture-sweep", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--held-sites", type=int, nargs="+")
    args = parser.parse_args()
    if args.capture_sweep and not any((args.input, args.output, args.held_sites)):
        capture_sweep(args.capture_sweep)
    elif args.input and args.output and args.held_sites and not args.capture_sweep:
        print(json.dumps(run(args.input, args.output, set(args.held_sites)), indent=2))
    else:
        parser.error("Supply --capture-sweep FILE or --input FILE --output DIRECTORY --held-sites IDS")
