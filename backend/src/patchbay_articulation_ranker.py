"""Fit and verify an offline timing-candidate ranker against a held recording."""

import argparse
import json
from pathlib import Path
from typing import TypedDict

import numpy as np
import onnx
import onnxruntime as ort  # type: ignore[import-untyped]
from numpy.typing import NDArray
from onnx import TensorProto, helper, numpy_helper


class Candidate(TypedDict):
    metrics: list[float]
    pastScore: float
    weightedRise: float
    meanChange: float
    limits: int


class Window(TypedDict):
    song: str
    modes: list[Candidate]


def observations(windows: list[Window]) -> NDArray[np.float32]:
    return np.asarray([
        [
            [*mode["metrics"], mode["pastScore"], window["modes"][0]["pastScore"],
             window["modes"][0]["metrics"][-1], *(float(i == j) for j in range(1, 5))]
            for i, mode in enumerate(window["modes"])
        ]
        for window in windows
    ], dtype=np.float32)


def targets(windows: list[Window]) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    attack_change = np.asarray([
        [mode["weightedRise"] * mode["meanChange"] for mode in window["modes"]]
        for window in windows
    ])
    limits = np.asarray(
        [[mode["limits"] for mode in window["modes"]] for window in windows], dtype=np.int64
    )
    return attack_change, limits


def expand(
    values: NDArray[np.float32], scale: NDArray[np.float32],
    left: NDArray[np.int64], right: NDArray[np.int64],
) -> NDArray[np.float32]:
    normalized = np.clip(values / scale, -8, 8)
    terms = normalized[:, :, left] * normalized[:, :, right]
    features = np.concatenate((normalized, terms), axis=-1)
    return features - features[:, :1]


def export(
    path: Path, scale: NDArray[np.float32], left: NDArray[np.int64],
    right: NDArray[np.int64], weights: NDArray[np.float32],
) -> None:
    def value(name: str, array: np.ndarray) -> onnx.TensorProto:
        return numpy_helper.from_array(array, name)

    nodes = [
        helper.make_node("Div", ["observations", "scale"], ["normalized"]),
        helper.make_node("Clip", ["normalized", "lo", "hi"], ["clipped"]),
        helper.make_node("Gather", ["clipped", "left"], ["a"], axis=2),
        helper.make_node("Gather", ["clipped", "right"], ["b"], axis=2),
        helper.make_node("Mul", ["a", "b"], ["terms"]),
        helper.make_node("Concat", ["clipped", "terms"], ["features"], axis=2),
        helper.make_node("Gather", ["features", "baseline"], ["hold"], axis=1),
        helper.make_node("Sub", ["features", "hold"], ["relative"]),
        helper.make_node("MatMul", ["relative", "weights"], ["gain"]),
    ]
    graph = helper.make_graph(
        nodes, "patchbay_articulation_ranker",
        [helper.make_tensor_value_info("observations", TensorProto.FLOAT, ["windows", 5, len(scale)])],
        [helper.make_tensor_value_info("gain", TensorProto.FLOAT, ["windows", 5])],
        [
            value("scale", scale), value("lo", np.array(-8, np.float32)),
            value("hi", np.array(8, np.float32)), value("left", left), value("right", right),
            value("baseline", np.array([0], np.int64)), value("weights", weights),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, path)


def fit(windows: list[Window]) -> tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.int64], NDArray[np.float32]]:
    raw = observations(windows)
    left, right = np.tril_indices(raw.shape[-1], -1)
    scale = np.maximum(raw.reshape(-1, raw.shape[-1]).std(axis=0), 1e-8)
    expanded = expand(raw, scale, left, right)
    matrix = expanded.reshape(-1, expanded.shape[-1]).astype(np.float64)
    image_change, limits = targets(windows)
    utility = image_change - 0.005 * limits
    reward = (utility - utility[:, :1]).ravel()
    weights = np.linalg.solve(
        matrix.T @ matrix + 25 * np.eye(matrix.shape[-1]), matrix.T @ reward,
    ).astype(np.float32)
    return scale, left, right, weights


def choices(scores: NDArray[np.float32], threshold: float) -> NDArray[np.int64]:
    best = scores.argmax(axis=1)
    return np.where(scores[np.arange(len(scores)), best] > threshold, best, 0)


def calibrate(windows: list[Window]) -> float:
    recordings = sorted({row["song"] for row in windows})
    if len(recordings) < 2:
        raise ValueError("Threshold calibration requires at least two training recordings")
    folds: list[tuple[NDArray[np.float32], NDArray[np.float64]]] = []
    for recording in recordings:
        train = [row for row in windows if row["song"] != recording]
        test = [row for row in windows if row["song"] == recording]
        scale, left, right, weights = fit(train)
        scores = expand(observations(test), scale, left, right) @ weights
        image_change, limits = targets(test)
        folds.append((scores, image_change - 0.005 * limits))

    def reward(threshold: float) -> tuple[float, float]:
        gains = [
            float((utility[np.arange(len(scores)), choices(scores, threshold)] - utility[:, 0]).mean())
            for scores, utility in folds
        ]
        return sum(gains) / len(gains), threshold

    return max([0.0, 0.002, 0.004, 0.008, 0.016, 0.032, float("inf")], key=reward)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--held", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    windows: list[Window] = [row for path in args.inputs for row in json.loads(path.read_text())]
    train = [row for row in windows if row["song"] != args.held]
    held = [row for row in windows if row["song"] == args.held]
    if not held or len({row["song"] for row in train}) < 2 or any(len(row["modes"]) != 5 for row in windows):
        parser.error("Expected at least two training recordings and a held recording with five candidates per window")
    threshold = calibrate(train)
    scale, left, right, weights = fit(train)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export(args.output, scale, left, right, weights)
    test = observations(held)
    session = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    result = session.run(["gain"], {"observations": test})[0]
    expected = expand(test, scale, left, right) @ weights
    np.testing.assert_allclose(result, expected, atol=1e-6)
    selected = choices(result, threshold)
    np.testing.assert_array_equal(selected, choices(expected, threshold))
    image_change, limits = targets(held)
    index = (np.arange(len(held)), selected)
    report = {
        "held": args.held, "windows": len(held), "model": str(args.output),
        "threshold": threshold if np.isfinite(threshold) else None,
        "changes": int(np.count_nonzero(selected)),
        "baselineImageChange": float(image_change[:, 0].mean()),
        "selectedImageChange": float(image_change[index].mean()),
        "baselineLimitedTicks": int(limits[:, 0].sum()),
        "selectedLimitedTicks": int(limits[index].sum()),
        "maxParityError": float(np.max(np.abs(result - expected))),
    }
    report_json = json.dumps(report, indent=2)
    args.output.with_suffix(".json").write_text(report_json + "\n", encoding="utf8")
    print(report_json)


if __name__ == "__main__":
    main()
