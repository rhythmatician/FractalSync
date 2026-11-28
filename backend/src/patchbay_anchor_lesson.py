"""Learn which nearby anchors have room for scale and turn gestures."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
import torch
from torch import nn


def run(source: Path, output: Path, relative_loss: bool = False) -> dict[str, object]:
    data = json.loads(source.read_text(encoding="utf8"))
    observations = torch.tensor([row["observation"] for row in data], dtype=torch.float32)
    caps = {float(row.get("probe_cap", 0.002)) for row in data}
    if len(caps) != 1 or not all(np.isfinite(cap) and cap > 0 for cap in caps):
        raise ValueError("Expected one positive probe cap across the dataset")
    effect_rate_cap = caps.pop()
    effects = ["scale", "turn"]
    extra_targets = []
    for effect, field in (("both", "joint_excursion"), ("rotating", "rotating_excursion")):
        if not all(field in row for row in data):
            break
        effects.append(effect)
        extra_targets.append(field)
    targets = [row["excursion"] + [row[field] for field in extra_targets] for row in data]
    target = torch.tensor(targets, dtype=torch.float32) / effect_rate_cap
    location = np.array([row["location"] for row in data])
    origins = np.array([row.get("origin", [-0.7569, 0.1439]) for row in data])
    unique_origins = np.unique(origins, axis=0)
    columns = np.unique(location[:, 0])
    if len(unique_origins) > 1:
        held_mask = (origins[:, None, :] == unique_origins[1::2]).all(axis=2).any(axis=1)
    else:
        held_mask = np.isin(location[:, 0], columns[2::3])
    fit, held = observations[~held_mask], observations[held_mask]
    fit_target, expected = target[~held_mask], target[held_mask]
    if not len(fit) or not len(held):
        raise ValueError("Need distinct fit and evaluation columns")

    torch.manual_seed(231)
    torch.set_num_threads(1)
    offset = fit.mean(dim=0)
    scale = fit.std(dim=0).clamp_min(1e-5)

    class Headroom(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("offset", offset)
            self.register_buffer("scale", scale)
            self.predict = nn.Sequential(
                nn.Linear(9, 24), nn.ReLU(), nn.Linear(24, target.shape[1]), nn.Sigmoid(),
            )

        def forward(self, observation: torch.Tensor) -> torch.Tensor:
            score = self.predict((observation - self.get_buffer("offset")) / self.get_buffer("scale"))
            return score * observation[:, 8:9]

    model = Headroom()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    for _ in range(250):
        optimizer.zero_grad()
        prediction = model(fit)
        if relative_loss:
            # The first nonzero probe is the minimum meaningful error scale.
            floor = 0.0001 / effect_rate_cap
            loss = nn.functional.mse_loss((prediction + floor).log(), (fit_target + floor).log())
        else:
            loss = nn.functional.mse_loss(prediction, fit_target)
        loss.backward()
        optimizer.step()

    output.mkdir(parents=True, exist_ok=True)
    path = output / "anchor-headroom.onnx"
    torch.onnx.export(
        model.eval(), (held[:1],), str(path), input_names=["player_location"],
        output_names=["headroom"], dynamic_axes={"player_location": {0: "anchor"}, "headroom": {0: "anchor"}},
        opset_version=18, dynamo=False,
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    predicted = session.run(["headroom"], {"player_location": held.numpy()})[0]
    with torch.no_grad():
        np.testing.assert_allclose(predicted, model(held).numpy(), atol=1e-5)
    actual = expected.numpy()
    chosen = predicted.argmax(axis=0)
    axis = np.arange(target.shape[1])
    rows = np.flatnonzero(held_mask)
    report = {
        "fit_anchors": len(fit), "held_anchors": len(held),
        "mean_absolute_error": (np.abs(actual - predicted).mean(axis=0) * effect_rate_cap).tolist(),
        "selected_location": location[rows[chosen]].tolist(),
        "selected_measured_headroom": (actual[chosen, axis] * effect_rate_cap).tolist(),
        "best_measured_headroom": (actual.max(axis=0) * effect_rate_cap).tolist(),
        "units": "analytic effect rate",
        "effects": effects,
        "probe_cap": effect_rate_cap,
        "relative_loss": relative_loss,
        "held_anchors_at_probe_cap": (actual >= 1.0).sum(axis=0).tolist(),
        "held_origins": np.unique(origins[held_mask], axis=0).tolist(),
        "reachable_held_anchors": sum(bool(data[index]["reachable"]) for index in rows),
    }
    by_origin = []
    for origin in np.unique(origins[held_mask], axis=0):
        candidates = np.flatnonzero((origins[held_mask] == origin).all(axis=1))
        feasible = np.array([
            index for index in candidates if data[rows[index]]["reachable"]
            and data[rows[index]]["observation"][8] == 1
        ], dtype=int)
        selected = feasible[predicted[feasible].argmax(axis=0)] if len(feasible) else None
        shortlist = feasible[np.argsort(-predicted[feasible], axis=0, kind="stable")[:8]]
        by_origin.append({
            "origin": origin.tolist(),
            "reachable_anchors": len(feasible),
            "selected_location": location[rows[selected]].tolist() if selected is not None else None,
            "selected_measured_headroom": (
                (actual[selected, axis] * effect_rate_cap).tolist() if selected is not None else None
            ),
            "best_measured_headroom": (
                (actual[feasible].max(axis=0) * effect_rate_cap).tolist() if len(feasible) else None
            ),
            "best_of_eight_predicted": (
                (actual[shortlist, axis].max(axis=0) * effect_rate_cap).tolist() if len(feasible) else None
            ),
        })
    report["by_held_origin"] = by_origin
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--relative-loss", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.input, args.output, args.relative_loss), indent=2))
