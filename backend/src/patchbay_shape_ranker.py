"""Fit an ONNX shape tie-breaker and evaluate it on held-out recordings."""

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
    trajectoryFeatures: list[float]
    futureScore: float
    predictedLimits: int
    actualLimits: int


class Window(TypedDict):
    candidates: list[Candidate]


class Recording(TypedDict):
    recording: str
    windows: list[Window]


def screened(window: Window) -> list[Candidate]:
    candidates = window["candidates"]
    minimum = min(candidate["predictedLimits"] for candidate in candidates)
    return [candidate for candidate in candidates if candidate["predictedLimits"] == minimum]


def observations(candidates: list[Candidate]) -> NDArray[np.float32]:
    values = np.asarray([candidate["trajectoryFeatures"] for candidate in candidates], dtype=np.float32)
    if values.shape != (len(candidates), 5) or not np.isfinite(values).all():
        raise ValueError("Expected five finite Rust trajectory features per candidate")
    return values


LABEL_LIMIT_PENALTY = 0.03


def fit(windows: list[Window], limit_penalty: float, within_window: bool = False) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    groups = [screened(window) for window in windows]
    candidates = [candidate for group in groups for candidate in group]
    values = observations(candidates).astype(np.float64)
    target = np.asarray([
        candidate["futureScore"] + (LABEL_LIMIT_PENALTY - limit_penalty) * candidate["actualLimits"]
        for candidate in candidates
    ])
    mean = values.mean(axis=0)
    spread = values.std(axis=0)
    spread[spread < 1e-12] = 1.0
    normalized = (values - mean) / spread
    target_mean = target.mean()
    if within_window:
        start = 0
        for group in groups:
            stop = start + len(group)
            normalized[start:stop] -= normalized[start:stop].mean(axis=0)
            target[start:stop] -= target[start:stop].mean()
            start = stop
    strength = np.linalg.solve(normalized.T @ normalized + 10.0 * np.eye(5),
                               normalized.T @ (target - target.mean()))
    weights = strength / spread
    bias = target_mean - mean @ weights
    return weights.astype(np.float32).reshape(5, 1), np.asarray([bias], dtype=np.float32)


def export(path: Path, weights: NDArray[np.float32], bias: NDArray[np.float32]) -> ort.InferenceSession:
    graph = helper.make_graph(
        [helper.make_node("Gemm", ["trajectory_features", "weights", "bias"], ["visibility_scores"])],
        "patchbay_shape_ranker",
        [helper.make_tensor_value_info("trajectory_features", TensorProto.FLOAT, ["candidate", 5])],
        [helper.make_tensor_value_info("visibility_scores", TensorProto.FLOAT, ["candidate", 1])],
        [numpy_helper.from_array(weights, "weights"), numpy_helper.from_array(bias, "bias")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def summarize(candidates: list[Candidate]) -> dict[str, float | int]:
    return {
        "score": sum(candidate["futureScore"] for candidate in candidates) / len(candidates),
        "visibility": sum(candidate["futureScore"] + LABEL_LIMIT_PENALTY * candidate["actualLimits"]
                          for candidate in candidates) / len(candidates),
        "limited_ticks": sum(candidate["actualLimits"] for candidate in candidates),
    }


def run(output: Path, inputs: list[Path], limit_penalty: float = LABEL_LIMIT_PENALTY,
        within_window: bool = False) -> list[dict[str, object]]:
    if not np.isfinite(limit_penalty) or limit_penalty < 0:
        raise ValueError("Expected a finite nonnegative training limit penalty")
    records: list[Recording] = [json.loads(path.read_text(encoding="utf8")) for path in inputs]
    names = [Path(record["recording"]).stem for record in records]
    if len(set(names)) != len(names) or len(names) < 2 or any(not record["windows"] for record in records):
        raise ValueError("Provide at least two distinct, nonempty recording datasets")
    output.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, object]] = []
    for name, held in zip(names, records, strict=True):
        weights, bias = fit([window for record in records if record is not held for window in record["windows"]],
                            limit_penalty, within_window)
        session = export(output / f"held-{name}.onnx", weights, bias)
        selected = []
        baseline = []
        for window in held["windows"]:
            candidates = screened(window)
            values = observations(candidates)
            scores = session.run(["visibility_scores"], {"trajectory_features": values})[0]
            expected = values @ weights + bias
            np.testing.assert_allclose(scores, expected, atol=1e-6)
            assert int(np.argmax(scores)) == int(np.argmax(expected))
            selected.append(candidates[int(np.argmax(scores))])
            baseline.append(candidates[0])
        results.append({
            "held_recording": name,
            "windows": len(held["windows"]),
            "training_limit_penalty": limit_penalty,
            "within_window": within_window,
            "fixed_order": summarize(baseline),
            "onnx_ranker": summarize(selected),
        })
    (output / "report.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit-penalty", type=float, default=LABEL_LIMIT_PENALTY)
    parser.add_argument("--within-window", action="store_true",
                        help="Fit relative scores among the screened candidates at each decision")
    parser.add_argument("inputs", nargs="+", type=Path)
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.output, arguments.inputs, arguments.limit_penalty,
                         arguments.within_window), indent=2))
