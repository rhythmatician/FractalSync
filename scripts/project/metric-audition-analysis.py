"""Offline image-timing diagnostics for native metric-audition exports.

This script consumes the native frames embedded in a validated audition HTML and
reuses metric-audition-egl.py to execute the exact Julia shader. It does not
evaluate a Map path or provide a training/runtime visual metric. RGB differences
are display-dependent diagnostics, not optical flow or calibrated perception.

The septic curve below is only the reference clock for an existing stopped
map-path/1 span. Positions and all rendering controls come from the Rust export.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Literal, Protocol, TypedDict, cast
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray


class Frame(TypedDict):
    time_seconds: float
    parameters: dict[str, float]


class Performance(TypedDict):
    frames: list[Frame]


class Audit(TypedDict):
    fps: int
    frame_count: int
    source_commit: str
    shader_sha256: str
    renderer_sha256: str
    shore_export_sha256: str
    sensitivity_export_sha256: str


class Payload(TypedDict):
    shore: Performance
    sensitivity: Performance
    renderer: str
    shader: str
    title: str
    width: int
    height: int
    audit: Audit


class Renderer(Protocol):
    backend: dict[str, str]
    width: int
    height: int

    def draw(self, frame: Frame) -> NDArray[np.uint8]: ...
    def close(self) -> None: ...


class RendererModule(Protocol):
    def Renderer(self, width: int, height: int, shader: str, adapter: str) -> Renderer: ...


class Quantile(TypedDict):
    activity_fraction: float
    time_seconds: float
    active_fraction: float
    reference_time_seconds: float
    offset_from_reference_seconds: float


class Window(TypedDict):
    from_active_fraction: float
    to_active_fraction: float
    activity_fraction: float
    reference_fraction: float


class Activity(TypedDict):
    status: Literal["measured", "no_rendered_activity"]
    total_accumulated_change: float
    mean_adjacent_change: float
    absolute_area_error: float | None
    signed_area_bias: float | None
    maximum_front_loading: float | None
    maximum_back_loading: float | None
    normalized_cumulative_change: list[float] | None
    active_sample_times_seconds: list[float]
    reference_septic_progress: list[float]
    quantiles: list[Quantile]
    windows: list[Window]


class EndpointThreshold(TypedDict):
    mean_absolute_rgb_threshold_255: float
    sustained_departure_seconds: float | None
    sustained_settle_seconds: float
    departure_active_fraction: float | None
    settle_active_fraction: float


class Hold(TypedDict):
    from_seconds: float
    to_seconds: float
    frame_intervals: int
    accumulated_change: float
    mean_adjacent_change: float
    maximum_adjacent_change: float


class Samples(TypedDict):
    time_seconds: list[float]
    adjacent_rgb_mae_255: list[float]
    adjacent_changed_pixel_fractions: dict[str, list[float]]
    rgb_mae_from_departure_255: list[float]
    rgb_mae_to_arrival_255: list[float]
    half_resolution_adjacent_rgb_mae_255: list[float]
    half_rate_adjacent_rgb_mae_255: list[float | None]


class Stream(TypedDict):
    rgb_activity: Activity
    changed_pixel_activity: dict[str, Activity]
    half_resolution_rgb_activity: Activity
    half_rate_rgb_activity: Activity
    endpoint_thresholds: list[EndpointThreshold]
    holds: list[Hold]
    samples: Samples


class Pair(TypedDict):
    title: str
    source_html: str
    source_html_sha256: str
    source_commit: str
    source_export_hashes: dict[str, str]
    shader_sha256: str
    uniform_adapter_sha256: str
    backend: dict[str, str]
    composite_dimensions: list[int]
    panel_dimensions: list[int]
    fps: int
    active_interval_seconds: list[float]
    paired_departure_pixels_equal: bool
    paired_arrival_pixels_equal: bool
    shore: Stream
    sensitivity: Stream


QUANTILES = (0.01, 0.05, 0.10, 0.50, 0.90, 0.95, 0.99)
PIXEL_THRESHOLDS = (1, 4, 8, 16)
ENDPOINT_THRESHOLDS = (0.25, 0.5, 1.0, 2.0, 4.0)
WINDOWS = ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0),
           (0.0, 0.125), (0.875, 1.0), (0.0, 0.1875), (0.8125, 1.0))


def reference_progress(u: NDArray[np.float64]) -> NDArray[np.float64]:
    """Diagnostic reference for the native stopped span; never generates c."""
    return 35 * u**4 - 84 * u**5 + 70 * u**6 - 20 * u**7


def activity(times: NDArray[np.float64], increments: NDArray[np.float64],
             start: float, end: float) -> Activity:
    selected = (times >= start - 1e-9) & (times <= end + 1e-9)
    t = times[selected]
    steps = increments[selected].copy()
    if len(t) < 2 or abs(t[0] - start) > 1e-9 or abs(t[-1] - end) > 1e-9:
        raise ValueError("The active span must include exact native sample boundaries.")
    # Each delta belongs to the interval ending at its frame. The first active
    # sample is the baseline, so exclude the preceding held-frame interval.
    steps[0] = 0
    total = float(steps.sum())
    u = (t - start) / (end - start)
    reference = reference_progress(u)
    result: Activity = {
        "status": "no_rendered_activity", "total_accumulated_change": total,
        "mean_adjacent_change": total / (len(t) - 1),
        "absolute_area_error": None, "signed_area_bias": None,
        "maximum_front_loading": None, "maximum_back_loading": None,
        "normalized_cumulative_change": None,
        "active_sample_times_seconds": t.tolist(),
        "reference_septic_progress": reference.tolist(), "quantiles": [], "windows": [],
    }
    if total <= 1e-12:
        return result
    cumulative = np.cumsum(steps) / total
    residual = cumulative - reference
    result.update({
        "status": "measured",
        "absolute_area_error": float(np.trapezoid(np.abs(residual), u)),
        "signed_area_bias": float(np.trapezoid(residual, u)),
        "maximum_front_loading": float(max(0.0, residual.max())),
        "maximum_back_loading": float(max(0.0, -residual.min())),
        "normalized_cumulative_change": cumulative.tolist(),
    })
    for q in QUANTILES:
        # searchsorted chooses the first crossing when the cumulative curve has
        # a plateau exactly at the requested quantile.
        i = int(np.searchsorted(cumulative, q, side="left"))
        crossing = float(np.interp(q, cumulative[max(0, i - 1):i + 1], t[max(0, i - 1):i + 1]))
        expected = float(np.interp(q, reference, t))
        result["quantiles"].append({
            "activity_fraction": q, "time_seconds": crossing,
            "active_fraction": (crossing - start) / (end - start),
            "reference_time_seconds": expected,
            "offset_from_reference_seconds": crossing - expected,
        })
    for a, b in WINDOWS:
        result["windows"].append({
            "from_active_fraction": a, "to_active_fraction": b,
            "activity_fraction": float(np.interp(b, u, cumulative) - np.interp(a, u, cumulative)),
            "reference_fraction": float(np.interp(b, u, reference) - np.interp(a, u, reference)),
        })
    return result


def half_resolution(pixels: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Area-average 2x2 blocks, retaining a partial final row/column if needed."""
    height, width = pixels.shape[:2]
    rows = np.arange(0, height, 2)
    columns = np.arange(0, width, 2)
    sums = np.add.reduceat(np.add.reduceat(pixels.astype(np.float32), rows, axis=0), columns, axis=1)
    counts = np.minimum(2, height - rows)[:, None] * np.minimum(2, width - columns)[None, :]
    return sums / counts[:, :, None].astype(np.float32)


def analyse_stream(renderer: Renderer, frames: list[Frame], start: float, end: float,
                   departure: NDArray[np.uint8], arrival: NDArray[np.uint8]) -> Stream:
    times = np.array([frame["time_seconds"] for frame in frames], dtype=np.float64)
    count = len(frames)
    adjacent = np.zeros(count)
    changed = {str(threshold): np.zeros(count) for threshold in PIXEL_THRESHOLDS}
    from_start = np.zeros(count)
    to_end = np.zeros(count)
    reduced_deltas = np.zeros(count)
    sparse_deltas = np.zeros(count)
    prior: NDArray[np.int16] | None = None
    prior_reduced: NDArray[np.float32] | None = None
    prior_sparse: NDArray[np.int16] | None = None
    departure_i16, arrival_i16 = departure.astype(np.int16), arrival.astype(np.int16)
    for i, frame in enumerate(frames):
        pixels = renderer.draw(frame)
        current = pixels.astype(np.int16)
        reduced = half_resolution(pixels)
        if prior is not None:
            delta = np.abs(current - prior)
            adjacent[i] = delta.mean()
            maximum_channel = delta.max(axis=2)
            for threshold in PIXEL_THRESHOLDS:
                changed[str(threshold)][i] = np.mean(maximum_channel > threshold)
        if prior_reduced is not None:
            reduced_deltas[i] = np.abs(reduced - prior_reduced).mean(dtype=np.float64)
        if i % 2 == 0:
            if prior_sparse is not None:
                sparse_deltas[i] = np.abs(current - prior_sparse).mean()
            prior_sparse = current
        from_start[i] = np.abs(current - departure_i16).mean()
        to_end[i] = np.abs(current - arrival_i16).mean()
        prior, prior_reduced = current, reduced
    active = (times >= start - 1e-9) & (times <= end + 1e-9)
    active_times = times[active]
    # Require the image to remain within the threshold for the entire rest of
    # the active move. A transient revisit is not treated as completion.
    suffix_end = np.maximum.accumulate(to_end[active][::-1])[::-1]
    suffix_start = np.minimum.accumulate(from_start[active][::-1])[::-1]
    thresholds: list[EndpointThreshold] = []
    for threshold in ENDPOINT_THRESHOLDS:
        settling = np.flatnonzero(suffix_end <= threshold)
        if not len(settling):
            raise ValueError("The exported arrival frame does not reproduce its own image.")
        departure_indices = np.flatnonzero(suffix_start > threshold)
        departed = float(active_times[departure_indices[0]]) if len(departure_indices) else None
        settled = float(active_times[settling[0]])
        thresholds.append({
            "mean_absolute_rgb_threshold_255": threshold,
            "sustained_departure_seconds": departed, "sustained_settle_seconds": settled,
            "departure_active_fraction": (departed - start) / (end - start) if departed is not None else None,
            "settle_active_fraction": (settled - start) / (end - start),
        })
    holds: list[Hold] = []
    for a, b in ((times[0], start), (end, times[-1])):
        selected = (times > a + 1e-9) & (times <= b + 1e-9)
        values = adjacent[selected]
        holds.append({
            "from_seconds": float(a), "to_seconds": float(b), "frame_intervals": len(values),
            "accumulated_change": float(values.sum()),
            "mean_adjacent_change": float(values.mean()) if len(values) else 0.0,
            "maximum_adjacent_change": float(values.max()) if len(values) else 0.0,
        })
    return {
        "rgb_activity": activity(times, adjacent, start, end),
        "changed_pixel_activity": {key: activity(times, values, start, end) for key, values in changed.items()},
        "half_resolution_rgb_activity": activity(times, reduced_deltas, start, end),
        "half_rate_rgb_activity": activity(times[::2], sparse_deltas[::2], start, end),
        "endpoint_thresholds": thresholds, "holds": holds,
        "samples": {
            "time_seconds": times.tolist(), "adjacent_rgb_mae_255": adjacent.tolist(),
            "adjacent_changed_pixel_fractions": {key: values.tolist() for key, values in changed.items()},
            "rgb_mae_from_departure_255": from_start.tolist(), "rgb_mae_to_arrival_255": to_end.tolist(),
            "half_resolution_adjacent_rgb_mae_255": reduced_deltas.tolist(),
            "half_rate_adjacent_rgb_mae_255": [float(value) if i % 2 == 0 else None for i, value in enumerate(sparse_deltas)],
        },
    }


VALIDATE_JS = r"""
import {readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
const [htmlPath, packagerPath, startText, endText] = process.argv.slice(1);
const {validatePair} = await import(pathToFileURL(packagerPath).href);
const source = await readFile(htmlPath, 'utf8');
const match = source.match(/<script id="data" type="application\/json">(.*?)<\/script>/s);
if (!match) throw Error('Missing audition payload.');
const data = JSON.parse(match[1]);
validatePair(data.shore, data.sensitivity);
const path = data.shore.project.instrument.c_path;
const start = Number(startText), end = Number(endText);
if (path?.version !== 'map-path/1' || path.time_coordinate !== 'song_seconds')
  throw Error('The septic reference requires a native stopped map-path/1 in song seconds.');
const span = path.nodes.filter(node => node.time >= start && node.time <= end);
if (span.length !== 2 || span[0].time !== start || span[1].time !== end)
  throw Error('The active interval must be one complete native stopped span.');
"""


def analyse(path: Path, module: RendererModule, start: float, end: float) -> Pair:
    node = os.environ.get("CODEX_PRIMARY_RUNTIME_NODE") or shutil.which("node")
    if not node:
        raise RuntimeError("Node is required to rerun the canonical audition pair validator.")
    subprocess.run([node, "--input-type=module", "-e", VALIDATE_JS, str(path.resolve()),
                    str(Path(__file__).with_name("metric-audition.mjs").resolve()), str(start), str(end)], check=True)
    source = path.read_bytes()
    match = re.search(r'<script id="data" type="application/json">(.*?)</script>', source.decode(), re.S)
    if match is None:
        raise ValueError("Missing audition payload.")
    data = cast(Payload, json.loads(match[1]))
    shader_hash = hashlib.sha256(data["shader"].encode()).hexdigest()
    renderer_hash = hashlib.sha256(data["renderer"].encode()).hexdigest()
    if shader_hash != data["audit"]["shader_sha256"] or renderer_hash != data["audit"]["renderer_sha256"]:
        raise ValueError("The embedded shader/renderer differs from its source audit.")
    fps = data["audit"]["fps"]
    start_index, end_index = round(start * fps), round(end * fps)
    if (start_index % 2 or end_index % 2 or abs(start_index / fps - start) > 1e-9
            or abs(end_index / fps - end) > 1e-9):
        raise ValueError("Active boundaries must lie on both the full-rate and half-rate sample grids.")
    if not (0 <= start_index < end_index < len(data["shore"]["frames"])):
        raise ValueError("The active interval lies outside the native export.")
    renderer = module.Renderer((data["width"] - 42) // 2, data["height"] - 158, data["shader"], data["renderer"])
    try:
        shore_departure = renderer.draw(data["shore"]["frames"][start_index])
        sensitivity_departure = renderer.draw(data["sensitivity"]["frames"][start_index])
        shore_arrival = renderer.draw(data["shore"]["frames"][end_index])
        sensitivity_arrival = renderer.draw(data["sensitivity"]["frames"][end_index])
        return {
            "title": data["title"], "source_html": str(path.resolve()),
            "source_html_sha256": hashlib.sha256(source).hexdigest(),
            "source_commit": data["audit"]["source_commit"],
            "source_export_hashes": {"shore": data["audit"]["shore_export_sha256"],
                                     "sensitivity": data["audit"]["sensitivity_export_sha256"]},
            "shader_sha256": shader_hash, "uniform_adapter_sha256": renderer_hash,
            "backend": renderer.backend, "composite_dimensions": [data["width"], data["height"]],
            "panel_dimensions": [renderer.width, renderer.height], "fps": fps,
            "active_interval_seconds": [start, end],
            "paired_departure_pixels_equal": bool(np.array_equal(shore_departure, sensitivity_departure)),
            "paired_arrival_pixels_equal": bool(np.array_equal(shore_arrival, sensitivity_arrival)),
            "shore": analyse_stream(renderer, data["shore"]["frames"], start, end, shore_departure, shore_arrival),
            "sensitivity": analyse_stream(renderer, data["sensitivity"]["frames"], start, end,
                                           sensitivity_departure, sensitivity_arrival),
        }
    finally:
        renderer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=float, default=1.0)
    parser.add_argument("--end", type=float, default=9.0)
    args = parser.parse_args()
    if not np.isfinite([args.start, args.end]).all() or args.start >= args.end:
        raise ValueError("Use a finite increasing active interval.")
    if args.output.resolve() in {path.resolve() for path in args.html}:
        raise ValueError("The report must not overwrite a source audition.")
    renderer_path = Path(__file__).with_name("metric-audition-egl.py")
    spec = importlib.util.spec_from_file_location("metric_audition_egl", renderer_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load the existing EGL diagnostic adapter.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    renderer_module = cast(RendererModule, module)
    results: list[Pair] = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f"{args.output.name}.{uuid4().hex}.partial")
    try:
        for path in args.html:
            print(json.dumps({"analysing": str(path)}), flush=True)
            pair = analyse(path, renderer_module, args.start, args.end)
            results.append(pair)
            report = {
                "format": "fractalsync-metric-image-timing-diagnostic", "version": 1,
                "capture_kind": "offscreen-egl-gles", "browser_validated": False,
                "interpretation": "Raw RGB image change is a display-dependent diagnostic, not a calibrated perceptual metric or optical flow.",
                "normalization": "Each trajectory's cumulative adjacent-image change is divided by that trajectory's own total change during the native active span.",
                "reference": "Stopped map-path/1 septic progress S(u)=35u^4-84u^5+70u^6-20u^7; used only as an offline timing reference.",
                "delta_convention": "Each sample stores change from its preceding frame; the departure frame contributes zero active change. Channel values are on the 0..255 scale.",
                "endpoint_convention": "Settling requires all subsequent active images to remain within the threshold of the arrival image. Departure requires all subsequent active images to stay beyond the threshold from the departure image.",
                "robustness": "Half resolution uses 2x2 area averages including partial edge blocks. Half rate uses every other native frame with no interpolation.",
                "analysis_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "egl_adapter_script_sha256": hashlib.sha256(renderer_path.read_bytes()).hexdigest(),
                "results": results,
            }
            temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            temporary.replace(args.output)
            print(json.dumps({"complete": str(path), "report": str(args.output),
                              "shore_absolute_area_error": pair["shore"]["rgb_activity"]["absolute_area_error"],
                              "sensitivity_absolute_area_error": pair["sensitivity"]["rgb_activity"]["absolute_area_error"]}), flush=True)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
