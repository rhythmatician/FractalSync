"""Sampled complement connectivity during the shared native-chart morph.

SPDX-License-Identifier: GPL-3.0-only
Offline research only. This script uses signs of the two literal signed fields,
never a heuristic-DE threshold as a physical distance. A cell is accepted only
when its eight corners and center have the camera's two-component sign vector.
Six-neighbor connectivity and distance to rejected cell centers are grid proxies;
same-sign samples do not certify absence of an intervening zero surface.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import hashlib
import heapq
import json
from pathlib import Path
from time import perf_counter
from typing import TypedDict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import distance_transform_edt, generate_binary_structure, label
from scipy.optimize import brentq

from morphology_motion import AMPLITUDES, PILOT_PHASES, parameters_at, reference_frame
from visible_recursion import Array, Parameters, signed_field, terminal

HERE = Path(__file__).resolve().parent
DEPTHS = (11, 12)
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int32]


class Trace(TypedDict):
    samples: int
    all_full_finite: bool
    minimum_executed_depth: int
    maximum_executed_depth: int
    maximum_outer_norm_inf: float
    minimum_folded_radius_squared: float
    floor_touched: bool


@dataclass
class FieldSamples:
    values: Array
    valid: BoolArray
    trace: Trace


@dataclass
class Grid:
    n: int
    extent: float
    step: float
    centers: Array
    codes: IntArray
    camera_code: int
    camera_values: Array
    seed: tuple[int, int, int]
    vertex_trace: Trace
    center_trace: Trace


def to_world(points: Array) -> Array:
    frame = reference_frame()
    return frame.center + points @ np.stack((frame.ex, frame.e, frame.normal))


def signed_layers(points: Array, p: Parameters) -> FieldSamples:
    """Evaluate both actual finite signed fields with one shared outer orbit."""
    z = np.asarray(points, dtype=np.float64).reshape(-1, 3).copy()
    derivative = np.ones(len(z))
    alive = np.ones(len(z), dtype=bool)
    counts = np.zeros(len(z), dtype=np.int32)
    touched = np.zeros(len(z), dtype=bool)
    values = np.full((len(z), 2), np.nan)
    maximum = float(np.max(np.abs(z)))
    minimum_r2 = float("inf")
    for stage in range(1, 13):
        alive &= np.isfinite(z).all(axis=1) & (np.max(np.abs(z), axis=1) < 60.)
        if not alive.any():
            break
        folded = 2*np.clip(z[alive], -p.csize, p.csize)-z[alive]
        r2 = np.sum(folded*folded, axis=1)
        minimum_r2 = min(minimum_r2, float(r2.min()))
        touched[alive] |= r2 <= 1e-30
        multiplier = np.maximum(p.size/np.maximum(r2, 1e-30), 1.)
        z[alive] = multiplier[:, None]*folded+p.constant
        derivative[alive] *= multiplier
        counts[alive] += 1
        maximum = max(maximum, float(np.max(np.abs(z[alive]))))
        if stage in DEPTHS:
            values[alive, stage-11] = .5*terminal(z[alive], p)/derivative[alive]
    valid = (counts == 12) & np.isfinite(values).all(axis=1) & ~touched
    trace: Trace = {"samples": len(z), "all_full_finite": bool(valid.all()),
                    "minimum_executed_depth": int(counts.min()),
                    "maximum_executed_depth": int(counts.max()),
                    "maximum_outer_norm_inf": maximum,
                    "minimum_folded_radius_squared": minimum_r2,
                    "floor_touched": bool(touched.any())}
    return FieldSamples(values, valid, trace)


def sign_codes(samples: FieldSamples) -> IntArray:
    result = (samples.values[:, 0] > 0).astype(np.int32)
    result += 2*(samples.values[:, 1] > 0).astype(np.int32)
    result[~samples.valid | (samples.values == 0).any(axis=1)] = -1
    return result


def sample_grid(n: int, extent: float, p: Parameters) -> Grid:
    if n < 2 or extent <= .1:
        raise ValueError("Need at least two cells per axis and a box containing the reference eye")
    axis = np.linspace(-extent, extent, n+1)
    vertices = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    vertex_samples = signed_layers(to_world(vertices.reshape(-1, 3)), p)
    vertex_codes = sign_codes(vertex_samples).reshape((n+1,)*3)
    middle = (axis[:-1]+axis[1:])/2
    centers = np.stack(np.meshgrid(middle, middle, middle, indexing="ij"), axis=-1)
    center_samples = signed_layers(to_world(centers.reshape(-1, 3)), p)
    codes = sign_codes(center_samples).reshape((n,)*3)
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                codes[codes != vertex_codes[i:i+n, j:j+n, k:k+n]] = -1
    camera = signed_layers(reference_frame().eye.reshape(1, 3), p)
    camera_code = int(sign_codes(camera)[0])
    camera_local = np.array([0., 0., .1])
    index = np.floor((camera_local+extent)/(2*extent/n)+1e-10).astype(int)
    index = np.clip(index, 0, n-1)
    return Grid(n, extent, 2*extent/n, centers, codes, camera_code,
                camera.values[0], tuple(int(v) for v in index),
                vertex_samples.trace, center_samples.trace)


def path_samples(points: Array, maximum_step: float) -> Array:
    pieces: list[Array] = []
    for a, b in zip(points[:-1], points[1:]):
        count = max(1, int(np.ceil(np.linalg.norm(b-a)/maximum_step)))
        pieces.append(a + np.arange(count)[:, None]/count*(b-a))
    pieces.append(points[-1:])
    return np.concatenate(pieces)


def widest_path(free: BoolArray, seed: tuple[int, int, int], goals: BoolArray,
                weights: Array) -> tuple[list[int], float | None]:
    """Maximize the minimum rejected-cell-center distance on a six-neighbor path."""
    n = free.shape[0]
    source = int(np.ravel_multi_index(seed, free.shape))
    free_flat, goal_flat, weights_flat = free.ravel(), goals.ravel(), weights.ravel()
    capacity = np.full(free.size, -1.)
    lengths = np.full(free.size, np.iinfo(np.int32).max, dtype=np.int32)
    parents = np.full(free.size, -1, dtype=np.int32)
    capacity[source], lengths[source] = weights_flat[source], 0
    queue: list[tuple[float, int, int]] = [(-capacity[source], 0, source)]
    while queue:
        negative, length, node = heapq.heappop(queue)
        current = -negative
        if current != capacity[node] or length != lengths[node]:
            continue
        if goal_flat[node]:
            route = [node]
            while route[-1] != source:
                route.append(int(parents[route[-1]]))
            return route[::-1], float(current)
        i, remainder = divmod(node, n*n)
        j, k = divmod(remainder, n)
        neighbors: list[int] = []
        if i: neighbors.append(node-n*n)
        if i+1 < n: neighbors.append(node+n*n)
        if j: neighbors.append(node-n)
        if j+1 < n: neighbors.append(node+n)
        if k: neighbors.append(node-1)
        if k+1 < n: neighbors.append(node+1)
        for neighbor in neighbors:
            if not free_flat[neighbor]:
                continue
            proposed = min(current, float(weights_flat[neighbor]))
            if proposed > capacity[neighbor] or (proposed == capacity[neighbor] and length+1 < lengths[neighbor]):
                capacity[neighbor], lengths[neighbor], parents[neighbor] = proposed, length+1, node
                heapq.heappush(queue, (-proposed, length+1, neighbor))
    return [], None


def analyze_grid(grid: Grid, p: Parameters, out: Path, stem: str,
                 save_arrays: bool = False) -> dict[str, object]:
    structure = generate_binary_structure(3, 1)
    all_components: dict[str, dict[str, int]] = {}
    for code in range(4):
        labels, count = label(grid.codes == code, structure)
        sizes = np.bincount(labels.ravel())[1:]
        all_components[str(code)] = {"components": int(count),
                                    "largest_cells": int(sizes.max()) if len(sizes) else 0}
    free = (grid.codes == grid.camera_code) & (grid.codes >= 0)
    labels, count = label(free, structure)
    seed_label = int(labels[grid.seed])
    component = labels == seed_label if seed_label else np.zeros_like(free)
    face_masks = {"minus_x": component[0], "plus_x": component[-1],
                  "minus_transverse": component[:, 0], "plus_transverse": component[:, -1],
                  "forward": component[:, :, 0], "backward": component[:, :, -1]}
    touched_faces = [name for name, face in face_masks.items() if face.any()]
    goals = np.zeros_like(free)
    goals[:, :, 0] = (np.abs(grid.centers[:, :, 0, 0]) <= .15) & (np.abs(grid.centers[:, :, 0, 1]) <= .15)
    goals &= component
    weights = distance_transform_edt(free, sampling=(grid.step,)*3)
    route, capacity = widest_path(component, grid.seed, goals, weights) if seed_label and goals.any() else ([], None)
    record: dict[str, object] = {"cells_per_axis": grid.n, "half_extent": grid.extent,
        "cell_size": grid.step, "camera_values": grid.camera_values.tolist(),
        "camera_sign_code": grid.camera_code, "seed_cell": list(grid.seed),
        "seed_cell_accepted": bool(seed_label), "sampled_components_by_sign_code": all_components,
        "camera_component_cells": int(component.sum()), "camera_component_touched_faces": touched_faces,
        "camera_component_min_normal_coordinate": float(grid.centers[:, :, :, 2][component].min()) if component.any() else None,
        "forward_target_connected": bool(goals.any()),
        "widest_rejected_cell_center_distance": capacity,
        "seed_rejected_cell_center_distance": float(weights[grid.seed]) if seed_label else None,
        "path_vertices": len(route), "vertex_trace": grid.vertex_trace, "center_trace": grid.center_trace}
    if route:
        assert capacity is not None
        local = np.vstack((np.array([0., 0., .1]), grid.centers.reshape(-1, 3)[route]))
        world = to_world(local)
        probes = path_samples(world, grid.step/4)
        checked = signed_layers(probes, p)
        check_codes = sign_codes(checked)
        violations = check_codes != grid.camera_code
        record.update(path_length=float(np.linalg.norm(np.diff(world, axis=0), axis=1).sum()),
                      path_check_samples=len(probes), path_check_violations=int(violations.sum()),
                      path_check_all_full=bool(checked.valid.all()),
                      path_local=local.tolist(), path_world=world.tolist(),
                      first_path_check_violation=probes[np.flatnonzero(violations)[0]].tolist() if violations.any() else None)
        path_record = {"scope": "Sampled grid path; no certified Euclidean clearance.",
                       "requested_interval_tube_radius": min(.0002, float(capacity)/10),
                       **record}
        (out / f"{stem}_path.json").write_text(json.dumps(path_record, indent=2, allow_nan=False)+"\n")
    if save_arrays:
        np.savez_compressed(out / f"{stem}_grid.npz", codes=grid.codes, component=component,
                            weights=weights.astype(np.float32), extent=grid.extent, step=grid.step)
    return record


def camera_scan(out: Path) -> dict[str, object]:
    phases = np.linspace(0., 1., 257)
    eye = reference_frame().eye.reshape(1, 3)
    records: list[dict[str, object]] = []
    for name, (a, b) in AMPLITUDES.items():
        values = np.array([signed_layers(eye, parameters_at(float(s), a, b)).values[0] for s in phases])
        crossings: list[dict[str, float | int]] = []
        for layer in range(2):
            changes = np.flatnonzero(values[:-1, layer]*values[1:, layer] < 0)
            for index in changes:
                lo, hi = float(phases[index]), float(phases[index+1])
                def f(s: float) -> float:
                    return float(signed_layers(eye, parameters_at(s, a, b)).values[0, layer])
                root = float(brentq(f, lo, hi, xtol=1e-14))
                crossings.append({"depth": layer+11, "phase_lower": lo, "phase_upper": hi,
                                  "phase_root": root, "signed_residual": f(root)})
        record = {"name": name, "a": a, "b": b, "sampled_phases": phases.tolist(),
                  "camera_signed_fields": values.tolist(),
                  "camera_field_minima": values.min(axis=0).tolist(),
                  "camera_field_maxima": values.max(axis=0).tolist(),
                  "camera_sign_crossings": crossings,
                  "closure_field_error": np.abs(values[0]-values[-1]).tolist()}
        records.append(record)
        print(json.dumps({"stage": "camera", "name": name,
                          "minima": record["camera_field_minima"],
                          "crossings": len(crossings)}), flush=True)
    result = {"scope": "Sampled signed-field phase crossings at a fixed eye, with numerical root refinement; no clearance inference from field magnitude.",
              "eye": eye[0].tolist(), "records": records}
    (out / "morphology_passages_camera.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    return result


def polyline_at(points: Array, phases: Array) -> Array:
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.r_[0., np.cumsum(lengths)]
    distance = phases*cumulative[-1]
    index = np.minimum(np.searchsorted(cumulative, distance, side="right")-1, len(lengths)-1)
    fraction = (distance-cumulative[index])/lengths[index]
    return points[index] + fraction[:, None]*(points[index+1]-points[index])


def check_route_phases(world: Array, a: float, b: float, phase_count: int = 257) -> dict[str, object]:
    probes = path_samples(world, .00025)
    phases = np.linspace(0., 1., phase_count)
    records: list[dict[str, object]] = []
    for phase in phases:
        samples = signed_layers(probes, parameters_at(float(phase), a, b))
        bad = sign_codes(samples) != 3
        records.append({"phase": float(phase), "violations": int(bad.sum()),
                        "all_full_finite": bool(samples.valid.all()),
                        "signed_minima": samples.values.min(axis=0).tolist(),
                        "first_violation": probes[np.flatnonzero(bad)[0]].tolist() if bad.any() else None})
    # This separate trajectory traverses the fixed polyline while phase advances.
    flight_phases = np.linspace(0., 1., 1025)
    positions = polyline_at(world, flight_phases)
    flight_fields = np.array([signed_layers(point[None, :], parameters_at(float(phase), a, b)).values[0]
                              for phase, point in zip(flight_phases, positions)])
    flight_bad = (flight_fields <= 0).any(axis=1) | ~np.isfinite(flight_fields).all(axis=1)
    return {"spatial_samples_per_phase": len(probes), "maximum_spatial_step": .00025,
            "phase_count": phase_count,
            "phases_with_route_violation": sum(int(record["violations"]) > 0 for record in records),
            "phase_records": records, "flight_samples": len(flight_phases),
            "flight_violation_samples": int(flight_bad.sum()),
            "flight_signed_minima": flight_fields.min(axis=0).tolist(),
            "flight_first_violation_phase": float(flight_phases[np.flatnonzero(flight_bad)[0]]) if flight_bad.any() else None,
            "flight_phase": flight_phases.tolist(), "flight_world": positions.tolist(),
            "flight_signed_fields": flight_fields.tolist()}


def fixed_route_scan(out: Path) -> None:
    source = out / "morphology_passages_static_s0000_n64_path.json"
    world = np.asarray(json.loads(source.read_text())["path_world"], dtype=np.float64)
    records = []
    for name, (a, b) in AMPLITUDES.items():
        record = {"name": name, "a": a, "b": b, **check_route_phases(world, a, b)}
        records.append(record)
        print(json.dumps({"stage": "fixed_route", "name": name,
                          "phase_violations": record["phases_with_route_violation"],
                          "flight_violations": record["flight_violation_samples"]}), flush=True)
        result = {"route_source": source.name, "route_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "scope": "Dense spatial/phase samples of one frozen baseline polyline, separate from independently rerouted connectivity. Not a continuous zero-exclusion proof.",
                  "records": records}
        (out / "morphology_passages_fixed_route.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


def refine_route_crossings(out: Path) -> None:
    source = out / "morphology_passages_static_s0000_n64_path.json"
    world = np.asarray(json.loads(source.read_text())["path_world"], dtype=np.float64)
    route_report = json.loads((out / "morphology_passages_fixed_route.json").read_text())
    positions = np.linspace(0., 1., 4097)
    world_samples = polyline_at(world, positions)
    records = []
    for route_record in route_report["records"]:
        if route_record["name"] not in ("medium", "larger"):
            continue
        worst = max(route_record["phase_records"], key=lambda r: r["violations"])
        phase, a, b = worst["phase"], route_record["a"], route_record["b"]
        p = parameters_at(phase, a, b)
        sampled = signed_layers(world_samples, p)
        crossings = []
        for layer in range(2):
            changes = np.flatnonzero(sampled.values[:-1, layer]*sampled.values[1:, layer] < 0)
            for index in changes:
                def f(position: float) -> float:
                    point = polyline_at(world, np.array([position]))
                    return float(signed_layers(point, p).values[0, layer])
                lo, hi = float(positions[index]), float(positions[index+1])
                root = float(brentq(f, lo, hi, xtol=1e-14))
                crossings.append({"depth": layer+11, "route_fraction": root,
                    "world": polyline_at(world, np.array([root]))[0].tolist(),
                    "signed_residual": f(root), "bracket_fraction": [lo, hi]})
        records.append({"name": route_record["name"], "phase": phase,
                        "all_full_finite": bool(sampled.valid.all()),
                        "crossings": crossings})
    report = {"scope": "Numerically refined sign changes on the frozen route. Residuals are signed-field values, not geometric distance errors or a root certificate.",
              "records": records}
    (out / "morphology_passages_route_crossings.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


def common_corridors(out: Path, n: int) -> None:
    phase_grid = [j/16 for j in range(17)]
    records: list[dict[str, object]] = []
    for name in ("modest", "larger"):
        a, b = AMPLITUDES[name]
        base = sample_grid(n, .2, parameters_at(0., a, b))
        common = base.codes == 3
        for phase in phase_grid[1:-1]:
            phase_grid_data = sample_grid(n, .2, parameters_at(phase, a, b))
            common &= phase_grid_data.codes == 3
        merged_codes = np.where(common, 3, -1).astype(np.int32)
        merged = replace(base, codes=merged_codes)
        stem = f"morphology_passages_corridor_{name}_n{n}"
        record = analyze_grid(merged, parameters_at(0., a, b), out, stem, save_arrays=True)
        record.update(name=name, a=a, b=b, intersection_phases=phase_grid,
                      interpretation="Intersection of sampled sign-consistent cell sets across phases; neither an interval parameter box nor a continuous tube certificate.")
        if "path_world" in record:
            world = np.asarray(record["path_world"], dtype=np.float64)
            route_check = check_route_phases(world, a, b)
            record["persistent_route_check"] = route_check
        records.append(record)
        print(json.dumps({"stage": "corridor", "name": name, "n": n,
                          "connected": record["forward_target_connected"],
                          "proxy": record["widest_rejected_cell_center_distance"]}), flush=True)
        (out / f"morphology_passages_corridor_n{n}.json").write_text(json.dumps({"records": records}, indent=2, allow_nan=False)+"\n")


def aperture_failures(out: Path) -> None:
    """Check two opening rays selected from the independent reference rendering."""
    rays = [("background_opening", [315, 115],
             [.268971931189768, .9596787805083742, -.08167458891238147],
             "Background pixel after eroding the reference background mask by two pixels", 3.01149),
            ("long_hit_opening", [200, 181],
             [-.1460624518574217, .9356704985532605, -.3212265217794],
             "Reference pixel with a distant reported first hit", 1.963758)]
    distances = np.linspace(0., .6, 6001)
    records = []
    for ray_name, pixel, direction, selection, reported_depth in rays:
        ray = np.array(direction)
        world = reference_frame().eye + distances[:, None]*ray
        trials = []
        for name in ("static", "modest", "larger"):
            a, b = AMPLITUDES[name]
            for phase in ([0.] if name == "static" else PILOT_PHASES):
                p = parameters_at(phase, a, b)
                samples = signed_layers(world, p)
                bad = sign_codes(samples) != 3
                first = int(np.flatnonzero(bad)[0]) if bad.any() else None
                trial: dict[str, object] = {"name": name, "a": a, "b": b, "phase": phase,
                    "violating_samples": int(bad.sum()), "signed_minima": samples.values.min(axis=0).tolist(),
                    "trace": samples.trace,
                    "first_violation_distance": float(distances[first]) if first is not None else None,
                    "first_violation_world": world[first].tolist() if first is not None else None}
                if first is not None and first > 0 and samples.valid[first] and samples.valid[first-1]:
                    layer = int(np.flatnonzero(samples.values[first] <= 0)[0])
                    def f(distance: float) -> float:
                        point = reference_frame().eye+distance*ray
                        return float(signed_layers(point[None, :], p).values[0, layer])
                    root = float(brentq(f, float(distances[first-1]), float(distances[first]), xtol=1e-14))
                    trial["first_entry_root"] = {"depth": layer+11, "ray_distance": root,
                        "world": (reference_frame().eye+root*ray).tolist(), "signed_residual": f(root)}
                trials.append(trial)
        records.append({"name": ray_name, "reference_pixel_top_left_480x320": pixel,
                        "selection": selection, "reference_reported_ray_depth": reported_depth,
                        "eye": reference_frame().eye.tolist(), "direction": direction,
                        "sampled_length": .6, "sample_count": len(distances), "step": .0001,
                        "trials": trials})
    result = {"scope": "Visible-opening ray classifications are heuristic. These independent signed-field samples and numerical entry roots test the actual selected ray, not Euclidean clearance. No alternative traversal timing was searched.",
              "records": records}
    (out / "morphology_passages_apertures.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


def verify_transcription() -> None:
    rng = np.random.default_rng(283)
    points = to_world(rng.uniform(-.2, .2, size=(128, 3)))
    p = parameters_at(.375, .015, .015)
    sampled = signed_layers(points, p)
    reference = np.column_stack([signed_field(points, depth, 0., p) for depth in DEPTHS])
    assert sampled.valid.all()
    assert np.max(np.abs(sampled.values-reference)) < 2e-14


def make_figures(out: Path) -> None:
    sweep = json.loads((out / "morphology_passages_sweep.json").read_text())["records"]
    baseline = json.loads((out / "morphology_passages_baseline.json").read_text())["records"]
    refined = json.loads((out / "morphology_passages_refine.json").read_text())["records"]
    route_report = json.loads((out / "morphology_passages_fixed_route.json").read_text())["records"]
    colors = {"small": "#2a9d8f", "modest": "#2878b5", "medium": "#e9a52b", "larger": "#c94c4c"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for name, color in colors.items():
        rows = [r for r in sweep if r["name"] == name]
        axes[0, 0].plot([r["phase"] for r in rows],
                        [r["widest_rejected_cell_center_distance"] for r in rows],
                        "o-", color=color, label=f"a=b={AMPLITUDES[name][0]:g}")
    axes[0, 0].set(xlabel="Morph phase", ylabel="Widest grid-distance proxy",
                   title="Every sampled phase connects to the forward target (48³)")
    axes[0, 0].legend(fontsize=8)
    for name, phase, label_text, color in [("static", 0., "Baseline", "#333333"),
        ("modest", .625, "0.015, phase 0.625", colors["modest"]),
        ("larger", .625, "0.04, phase 0.625", colors["larger"]),
        ("larger", .75, "0.04, phase 0.75", "#964b9b")]:
        rows = [r for r in baseline+refined+sweep if r["name"] == name and r["phase"] == phase]
        unique = {r["cells_per_axis"]: r for r in rows}
        rows = [unique[n] for n in sorted(unique)]
        axes[0, 1].plot([r["cells_per_axis"] for r in rows],
                        [r["widest_rejected_cell_center_distance"] for r in rows], "o-", label=label_text, color=color)
    axes[0, 1].set(xlabel="Cells per axis", ylabel="Widest grid-distance proxy",
                   title="Bottleneck size remains resolution-dependent")
    axes[0, 1].legend(fontsize=8)
    for row in route_report:
        if row["name"] == "static":
            continue
        phases = row["phase_records"]
        axes[1, 0].plot([p["phase"] for p in phases],
                        [p["violations"]/row["spatial_samples_per_phase"] for p in phases],
                        color=colors[row["name"]], label=f"a=b={row['a']:g}")
    axes[1, 0].set(xlabel="Morph phase", ylabel="Fraction of frozen-route samples on another signed side",
                   title="The same baseline route fails for the two larger loops")
    axes[1, 0].legend(fontsize=8)
    for filename, label_text, color in [
        ("morphology_passages_static_s0000_n64_path.json", "Baseline route", "#333333"),
        ("morphology_passages_corridor_modest_n48_path.json", "0.015 common-phase route", colors["modest"]),
        ("morphology_passages_corridor_larger_n48_path.json", "0.04 common-phase route", colors["larger"])]:
        route = np.asarray(json.loads((out / filename).read_text())["path_local"])
        axes[1, 1].plot(route[:, 0], route[:, 2], label=label_text, color=color)
    axes[1, 1].scatter([0], [.1], marker="*", s=80, color="#2878b5", zorder=5)
    axes[1, 1].set(xlabel="Reflected-axis coordinate relative to mark", ylabel="Normal coordinate (forward is downward)",
                   title="Different fixed routes, projected into the camera plane", aspect="equal")
    axes[1, 1].legend(fontsize=8)
    for ax in axes.ravel():
        ax.grid(alpha=.2)
    fig.suptitle("Sampled connectivity and persistent routes, not certified clearance", fontsize=14)
    fig.savefig(out / "morphology_passages_summary.png", dpi=160)
    plt.close(fig)

    world = np.asarray(json.loads((out / "morphology_passages_static_s0000_n64_path.json").read_text())["path_world"])
    route_fraction = np.linspace(0., 1., 513)
    centerline = polyline_at(world, route_fraction)
    offsets = np.linspace(-.12, .12, 321)
    points = centerline[None, :, :]+offsets[:, None, None]*reference_frame().e
    length = float(np.linalg.norm(np.diff(world, axis=0), axis=1).sum())
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), constrained_layout=True)
    large_record = next(row for row in route_report if row["name"] == "larger")
    worst_phase = max(large_record["phase_records"], key=lambda row: row["violations"])["phase"]
    panels = [("Baseline", 0., 0.), ("Modest loop", .015, .625), ("Larger loop", .04, worst_phase)]
    for ax, (name, amplitude, phase) in zip(axes, panels):
        samples = signed_layers(points.reshape(-1, 3), parameters_at(phase, amplitude, amplitude))
        values = samples.values.reshape(len(offsets), len(route_fraction), 2)
        same_side = (values > 0).all(axis=2)
        ax.pcolormesh(route_fraction*length, offsets, same_side, shading="nearest",
                      cmap=ListedColormap(["#f8dede", "#eef4f8"]), vmin=0, vmax=1)
        ax.contour(route_fraction*length, offsets, values[:, :, 0], levels=[0], colors=["#d64f87"], linewidths=.8)
        ax.contour(route_fraction*length, offsets, values[:, :, 1], levels=[0], colors=["#25a8bc"], linewidths=.8)
        ax.axhline(0, color="#111111", lw=1.2, ls="--")
        ax.set(title=f"{name}: a=b={amplitude:g}, phase={phase:g}",
               ylabel="Offset along fixed transverse axis", xlabel="Arc length along the frozen baseline polyline")
        if (samples.values > 0).all():
            ax.text(.015, .9, "No sampled zero contour in this transverse section", transform=ax.transAxes, fontsize=10)
    axes[0].plot([], [], color="#d64f87", label="Depth-11 zero contour")
    axes[0].plot([], [], color="#25a8bc", label="Depth-12 zero contour")
    axes[0].plot([], [], color="#111111", ls="--", label="Frozen route")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Numerical zero contours on a 2D surface around the route; not a clearance bound", fontsize=13)
    fig.savefig(out / "morphology_passages_route_sections.png", dpi=160)
    plt.close(fig)


def run_grids(out: Path, stage: str, sizes: list[int]) -> None:
    records: list[dict[str, object]] = []
    if stage == "baseline":
        trials = [("static", 0., 0., 0.)]
    elif stage == "refine":
        trials = [(name, *AMPLITUDES[name], phase)
                  for name, phase in [("modest", .625), ("larger", .625), ("larger", .75)]]
    else:
        trials = [(name, a, b, phase) for name, (a, b) in AMPLITUDES.items()
                  for phase in (PILOT_PHASES if name != "static" else [0.])]
    for name, a, b, phase in trials:
        for n in sizes:
            start = perf_counter()
            p = parameters_at(phase, a, b)
            grid = sample_grid(n, .2, p)
            stem = f"morphology_passages_{name}_s{round(phase*1000):04d}_n{n}"
            record = analyze_grid(grid, p, out, stem, save_arrays=stage in ("baseline", "refine"))
            record.update(name=name, a=a, b=b, phase=phase, elapsed_seconds=perf_counter()-start)
            records.append(record)
            summary = {key: record[key] for key in ["name", "phase", "cells_per_axis",
                "seed_cell_accepted", "camera_component_cells", "forward_target_connected",
                "widest_rejected_cell_center_distance", "elapsed_seconds"]}
            print(json.dumps(summary), flush=True)
            result = {"method": "Corners-and-center sign-consistent cells; 6-neighbor complement connectivity; EDT to rejected cell centers; extracted-path quarter-step checks.",
                      "distance_scope": "Every reported distance is a grid proxy, not a true-distance estimate or clearance certificate.",
                      "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      "records": records}
            (out / f"morphology_passages_{stage}.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "evidence")
    parser.add_argument("--stage", choices=["camera", "baseline", "sweep", "refine", "routes", "corridor", "apertures", "figures", "all"], default="all")
    parser.add_argument("--sizes", type=int, nargs="+", default=None,
                        help="Grid-stage resolution override; the all-stage reproduction uses its frozen reference sizes")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "all" and args.sizes is not None:
        parser.error("Use a specific grid stage with --sizes; --stage all reproduces the frozen study")
    verify_transcription()
    if args.stage in ["camera", "all"]:
        camera_scan(args.out)
    if args.stage in ["baseline", "all"]:
        sizes = args.sizes or [32, 48, 64, 96]
        run_grids(args.out, "baseline", sorted(set(sizes+[64])) if args.stage == "all" else sizes)
    if args.stage in ["sweep", "all"]:
        run_grids(args.out, "sweep", args.sizes or [48])
    if args.stage in ["refine", "all"]:
        run_grids(args.out, "refine", args.sizes or [32, 64, 96])
    if args.stage in ["routes", "all"]:
        fixed_route_scan(args.out)
        refine_route_crossings(args.out)
    if args.stage in ["corridor", "all"]:
        common_corridors(args.out, (args.sizes or [48])[0])
    if args.stage in ["apertures", "all"]:
        aperture_failures(args.out)
    if args.stage in ["figures", "all"]:
        make_figures(args.out)


if __name__ == "__main__":
    main()
