"""Finite-shell/inverse-return correspondence for issue #283.

SPDX-License-Identifier: GPL-3.0-only
Offline diagnostics only. No runtime or training code imports this module.
Formula adapted from the attributed sibling fractal-family-screening/pseudo.glsl.
All floating-point results are numerical evidence, not clearance certificates.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import TypedDict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq
from scipy.spatial import cKDTree

Array = NDArray[np.float64]
HERE = Path(__file__).resolve().parent


class Quantiles(TypedDict):
    min: float
    median: float
    p95: float
    max: float


class OrbitRecord(TypedDict):
    initial_radius: float
    all_30_steps_admissible: bool
    first_contraction: float
    last_contraction: float
    first_rotation_degrees: float
    last_rotation_degrees: float
    contraction_absolute_error: list[float]
    angle_absolute_error_radians: list[float]
    points: list[list[float]]


class ReturnReport(TypedDict):
    mark: list[float]
    multiplier: float
    inverse_scale: float
    inverse_lifted_angle_degrees: float
    orbits: list[OrbitRecord]


class TraceReport(TypedDict):
    minimum_executed_outer_steps: int
    maximum_executed_outer_steps: int
    maximum_outer_norm_inf: float
    minimum_folded_radius_squared: float
    guard_floor_activated: bool


class TransportReport(TypedDict):
    depth: int
    delta: float
    section_root_count: int
    admissible_pulled_roots: int
    source_root_abs_residual: Quantiles
    transport_identity_abs_error: Quantiles
    next_depth_abs_field_residual: Quantiles
    same_depth_abs_field_residual: Quantiles
    sampled_target_section_root_distance: Quantiles
    forward_scale_at_pulled_point: Quantiles
    inverse_forward_roundtrip_error: Quantiles
    inverse_forward_scale_max_error: float
    minimum_x_fold_margin: float
    minimum_yz_fold_margin: float
    minimum_inversion_multiplier_margin: float
    source_orbit_trace: TraceReport
    pulled_orbit_trace: TraceReport


class WallChain(TypedDict):
    delta: float
    seed: list[float]
    all_steps_admissible: bool
    depths: list[int]
    pointwise_transported_offset: list[float]
    same_offset_abs_field: list[float]
    transported_offset_abs_field: list[float]
    fixed_multiplier_offset_abs_field: list[float]
    radial_contractions: list[float]
    signed_turn_degrees: list[float]
    points: list[list[float]]


@dataclass(frozen=True)
class Parameters:
    size: float
    csize: Array
    constant: Array
    offset: Array
    menger_offset: Array
    shell_offset: float = 0.00262
    inner_iterations: int = 5
    menger_scale: float = 3.0


BASE = Parameters(
    1.06348,
    np.array([1.0084, 1.0, 1.0084]),
    np.array([1.97016, -0.03052, -0.1194]),
    np.array([0.55552, 0.48148, -0.1852]),
    np.array([1.4898, 1.95918, 1.10202]),
)


def terminal(points: Array, p: Parameters = BASE) -> Array:
    """Literal finite inner Menger field, before abs/outer normalization."""
    z = np.sort(np.abs(points - p.offset), axis=-1)[:, ::-1]
    z[:, 2] = np.where(z[:, 2] < 1 / 3, 2 / 3 - z[:, 2], z[:, 2])
    counts = np.zeros(len(z), dtype=np.int64)
    for _ in range(p.inner_iterations):
        active = np.sum(z * z, axis=1) < 100
        if not np.any(active):
            break
        a = p.menger_scale * (z[active] - p.menger_offset) + p.menger_offset
        a = np.sort(np.abs(a), axis=1)[:, ::-1]
        h = p.menger_offset[2] / 3
        a[:, 2] = np.where(a[:, 2] < h, 2 * h - a[:, 2], a[:, 2])
        z[active] = a
        counts[active] += 1
    return (z[:, 0] - p.menger_offset[0]) * p.menger_scale ** (-counts.astype(float))


def signed_field(points: Array, depth: int, delta: float, p: Parameters = BASE) -> Array:
    """Signed expression inside renderer's final abs, with actual bailout."""
    if not 0 <= depth <= 32:
        raise ValueError("The source shader supports 0..32 outer stages")
    z = np.asarray(points, dtype=float).reshape(-1, 3).copy()
    derivative = np.ones(len(z))
    for _ in range(depth):
        active = np.max(np.abs(z), axis=1) < 60
        if not np.any(active):
            break
        a = 2 * np.clip(z[active], -p.csize, p.csize) - z[active]
        k = np.maximum(p.size / np.maximum(np.sum(a * a, axis=1), 1e-30), 1)
        z[active] = k[:, None] * a + p.constant
        derivative[active] *= k
    return 0.5 * terminal(z, p) / derivative - delta


def trace(points: Array, depth: int, p: Parameters = BASE) -> TraceReport:
    """Audit executed stage counts, bailout and inversion-floor exposure."""
    z = points.copy()
    counts = np.zeros(len(z), dtype=np.int64)
    maximum = float(np.max(np.abs(z)))
    min_r2 = float("inf")
    for _ in range(depth):
        active = np.max(np.abs(z), axis=1) < 60
        if not np.any(active):
            break
        a = 2 * np.clip(z[active], -p.csize, p.csize) - z[active]
        r2 = np.sum(a * a, axis=1)
        min_r2 = min(min_r2, float(r2.min()))
        k = np.maximum(p.size / np.maximum(r2, 1e-30), 1)
        z[active] = k[:, None] * a + p.constant
        counts[active] += 1
        maximum = max(maximum, float(np.max(np.abs(z))))
    return {"minimum_executed_outer_steps": int(counts.min()),
            "maximum_executed_outer_steps": int(counts.max()),
            "maximum_outer_norm_inf": maximum,
            "minimum_folded_radius_squared": min_r2,
            "guard_floor_activated": min_r2 <= 1e-30}


def inverse_branch(points: Array, p: Parameters = BASE) -> tuple[Array, Array, NDArray[np.bool_]]:
    """Inverse of the +X reflection, Y/Z inside, active-inversion branch."""
    z = np.asarray(points).reshape(-1, 3)
    w = z - p.constant
    r2 = np.sum(w * w, axis=1)
    folded = p.size * w / r2[:, None]
    x = folded.copy()
    x[:, 0] = 2 * p.csize[0] - folded[:, 0]
    k = r2 / p.size
    admissible = (
        (x[:, 0] > p.csize[0])
        & np.all(np.abs(x[:, 1:]) < p.csize[1:], axis=1)
        & (k > 1)
        & (np.sum(folded * folded, axis=1) > 1e-30)
        & (np.max(np.abs(x), axis=1) < 60)
        & (np.max(np.abs(z), axis=1) < 60)
    )
    return x, k, admissible


def mark(p: Parameters = BASE) -> tuple[Array, float, float, Array]:
    rho = float(np.linalg.norm(p.constant[1:]))
    a = rho * rho
    b = (2 * p.csize[0] - p.constant[0]) ** 2
    k = brentq(lambda v: v * (a / (v - 1) ** 2 + b / (v + 1) ** 2) - p.size,
               1 + 1e-10, 4, xtol=1e-14)
    x = np.array([(2 * k * p.csize[0] + p.constant[0]) / (k + 1),
                  p.constant[1] / (1 - k), p.constant[2] / (1 - k)])
    e = np.r_[0.0, -p.constant[1:] / rho]
    theta = float(2 * np.arctan2(rho / (k - 1), (2 * p.csize[0] - p.constant[0]) / (k + 1)))
    return x, k, theta, e


def plane_points(u: Array, v: Array, center: Array, transverse: Array) -> Array:
    return center + u.reshape(-1, 1) * np.array([1., 0., 0.]) + v.reshape(-1, 1) * transverse


def section_roots(depth: int, delta: float, extent: float = 0.3,
                  resolution: int = 401) -> tuple[Array, Array, Array, Array]:
    """Bisection-refined sign crossings on the marked branch's rotation plane."""
    center, _, _, e = mark()
    axis = np.linspace(-extent, extent, resolution)
    u, v = np.meshgrid(axis, axis)
    points = plane_points(u, v, center, e)
    field = signed_field(points, depth, delta).reshape(resolution, resolution)
    edges = np.argwhere(field[:, :-1] * field[:, 1:] < 0)
    # At most 6000 roots; deterministic subsampling keeps artifacts compact.
    if len(edges) > 6000:
        edges = edges[np.linspace(0, len(edges) - 1, 6000).astype(int)]
    lo = axis[edges[:, 1]].copy()
    hi = axis[edges[:, 1] + 1].copy()
    vs = axis[edges[:, 0]]
    flo = field[edges[:, 0], edges[:, 1]]
    for _ in range(42):
        mid = (lo + hi) * 0.5
        fm = signed_field(plane_points(mid, vs, center, e), depth, delta)
        same = (fm > 0) == (flo > 0)
        lo = np.where(same, mid, lo)
        flo = np.where(same, fm, flo)
        hi = np.where(same, hi, mid)
    roots = plane_points((lo + hi) * 0.5, vs, center, e)
    return roots, axis, field, e


def quantiles(values: Array) -> Quantiles:
    q = np.quantile(values, [0, 0.5, 0.95, 1])
    return {"min": float(q[0]), "median": float(q[1]), "p95": float(q[2]), "max": float(q[3])}


def coordinates(points: Array, center: Array, transverse: Array) -> Array:
    d = points - center
    return np.c_[d[:, 0], d @ transverse]


def transport_case(depth: int, delta: float) -> tuple[TransportReport, Array, Array, Array, Array]:
    roots, axis, grid, transverse = section_roots(depth, delta)
    pulled, k, valid = inverse_branch(roots)
    roots, pulled, k = roots[valid], pulled[valid], k[valid]
    before = signed_field(roots, depth, delta)
    after = signed_field(pulled, depth + 1, delta)
    actual_fold = 2 * np.clip(pulled, -BASE.csize, BASE.csize) - pulled
    actual_k = np.maximum(BASE.size / np.maximum(np.sum(actual_fold * actual_fold, axis=1), 1e-30), 1)
    actual_forward = actual_k[:, None] * actual_fold + BASE.constant
    roundtrip = np.linalg.norm(actual_forward - roots, axis=1)
    prediction = before / k - delta * (1 - 1 / k)
    same_depth = signed_field(pulled, depth, delta)
    center, _, _, _ = mark()
    target_roots, _, _, _ = section_roots(depth + 1, delta)
    tree = cKDTree(coordinates(target_roots, center, transverse))
    distances, _ = tree.query(coordinates(pulled, center, transverse))
    assert np.max(np.abs(before)) < 2e-12
    assert np.max(np.abs(after - prediction)) < 2e-12
    assert roundtrip.max() < 2e-12
    result: TransportReport = {
        "depth": depth, "delta": delta, "section_root_count": int(len(valid)),
        "admissible_pulled_roots": int(np.sum(valid)),
        "source_root_abs_residual": quantiles(np.abs(before)),
        "transport_identity_abs_error": quantiles(np.abs(after - prediction)),
        "next_depth_abs_field_residual": quantiles(np.abs(after)),
        "same_depth_abs_field_residual": quantiles(np.abs(same_depth)),
        "sampled_target_section_root_distance": quantiles(distances),
        "forward_scale_at_pulled_point": quantiles(k),
        "inverse_forward_roundtrip_error": quantiles(roundtrip),
        "inverse_forward_scale_max_error": float(np.max(np.abs(actual_k - k))),
        "minimum_x_fold_margin": float(np.min(pulled[:, 0] - BASE.csize[0])),
        "minimum_yz_fold_margin": float(np.min(BASE.csize[1:] - np.abs(pulled[:, 1:]))),
        "minimum_inversion_multiplier_margin": float(np.min(k - 1)),
        "source_orbit_trace": trace(roots, depth),
        "pulled_orbit_trace": trace(pulled, depth + 1),
    }
    return result, roots, pulled, axis, grid


def orbit_probe() -> ReturnReport:
    center, k0, theta, e = mark()
    starts = np.array([center + r * (0.8 * np.array([1., 0., 0.]) + 0.6 * e)
                       for r in [0.04, 0.01, 0.0025, 0.000625]])
    results: list[OrbitRecord] = []
    for x0 in starts:
        x = x0.copy()[None, :]
        points = [x0.copy()]
        scales = []
        validities = []
        for _ in range(30):
            x, k, valid = inverse_branch(x)
            points.append(x[0].copy())
            scales.append(float(k[0]))
            validities.append(bool(valid[0]))
        xy = coordinates(np.array(points), center, e)
        lengths = np.linalg.norm(xy, axis=1)
        angles = np.unwrap(np.arctan2(xy[:, 1], xy[:, 0]))
        # The true lift is near -pi. Correct each principal increment to that lift.
        increments = np.diff(angles)
        increments = -theta + ((increments + theta + np.pi) % (2 * np.pi) - np.pi)
        ratio = lengths[1:] / lengths[:-1]
        results.append({"initial_radius": float(lengths[0]),
                        "all_30_steps_admissible": all(validities),
                        "first_contraction": float(ratio[0]), "last_contraction": float(ratio[-1]),
                        "first_rotation_degrees": float(np.degrees(increments[0])),
                        "last_rotation_degrees": float(np.degrees(increments[-1])),
                        "contraction_absolute_error": np.abs(ratio - 1 / k0).tolist(),
                        "angle_absolute_error_radians": np.abs(increments + theta).tolist(),
                        "points": np.array(points).tolist()})
    return {"mark": center.tolist(), "multiplier": k0, "inverse_scale": 1 / k0,
            "inverse_lifted_angle_degrees": float(np.degrees(-theta)), "orbits": results}


def wall_chains(cases: list[tuple[TransportReport, Array, Array, Array, Array]]) -> list[WallChain]:
    """Follow actual wall seeds, increasing finite depth only up to shader cap."""
    center, k0, theta, e = mark()
    records: list[WallChain] = []
    for result, roots, _, _, _ in cases:
        seed = roots[np.argmin(np.linalg.norm(roots - center, axis=1))]
        point = seed.copy()[None, :]
        delta = result["delta"]
        product = 1.
        points = []
        offsets = []
        fixed = []
        transported = []
        linearized = []
        validities = []
        for j in range(21):
            points.append(point[0].copy())
            offsets.append(delta / product)
            fixed.append(float(abs(signed_field(point, 11 + j, delta)[0])))
            transported.append(float(abs(signed_field(point, 11 + j, delta / product)[0])))
            linearized.append(float(abs(signed_field(point, 11 + j, delta / k0**j)[0])))
            point, k, valid = inverse_branch(point)
            product *= float(k[0])
            validities.append(bool(valid[0]))
        xy = coordinates(np.array(points), center, e)
        radii = np.linalg.norm(xy, axis=1)
        angles = np.arctan2(xy[:, 1], xy[:, 0])
        turns = -theta + ((np.diff(angles) + theta + np.pi) % (2 * np.pi) - np.pi)
        assert all(validities)
        assert max(transported) < 2e-12
        records.append({"delta": delta, "seed": seed.tolist(), "all_steps_admissible": all(validities),
                        "depths": list(range(11, 32)), "pointwise_transported_offset": offsets,
                        "same_offset_abs_field": fixed, "transported_offset_abs_field": transported,
                        "fixed_multiplier_offset_abs_field": linearized,
                        "radial_contractions": (radii[1:] / radii[:-1]).tolist(),
                        "signed_turn_degrees": np.degrees(turns).tolist(),
                        "points": np.array(points).tolist()})
    return records


def plot_wall_chains(chains: list[WallChain], output: Path) -> None:
    _, k0, theta, _ = mark()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
    for chain, color in zip(chains, ["#397aa8", "#d75a3e"]):
        label = f"Seed wall δ={chain['delta']:g}"
        axes[0].semilogy(range(21), np.maximum(chain["same_offset_abs_field"], 1e-17),
                         color=color, label=label)
        axes[1].plot(range(1, 21), chain["radial_contractions"], color=color, label=label)
        axes[2].plot(range(1, 21), chain["signed_turn_degrees"], color=color, label=label)
    positive = chains[1]
    axes[0].semilogy(range(21), np.maximum(positive["transported_offset_abs_field"], 1e-17),
                     ":", color="#27935f", label="Pointwise transported δ / Λ")
    axes[0].semilogy(range(21), np.maximum(positive["fixed_multiplier_offset_abs_field"], 1e-17),
                     "--", color="#916bba", label="Uniform δ / k*^j approximation")
    axes[1].axhline(1 / k0, color="black", linestyle="--", label=f"1/k*={1/k0:.6f}")
    axes[2].axhline(np.degrees(-theta), color="black", linestyle="--", label=f"−θ*={np.degrees(-theta):.3f}°")
    for ax in axes:
        ax.set_xlabel("Inverse steps j (finite depth N=11+j)")
        ax.legend(fontsize=8)
        ax.grid(alpha=.15)
    axes[0].set(title="Does a wall point stay on the next shell?", ylabel="Absolute signed-field residual")
    axes[1].set(title="Contraction of actual wall-seed orbits", ylabel="Distance to mark: r[j]/r[j−1]")
    axes[2].set(title="Signed rotation of wall-seed orbits", ylabel="Degrees per inverse step")
    fig.suptitle("The return coordinates predict local motion; the finite shell needs its own covariance law", fontsize=13)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def plot_transport(cases: list[tuple[TransportReport, Array, Array, Array, Array]], output: Path) -> None:
    center, _, _, e = mark()
    fig, axes = plt.subplots(2, 2, figsize=(11, 10), layout="constrained")
    for row, (result, roots, pulled, axis, grid) in enumerate(cases):
        depth = int(result["depth"])
        delta = float(result["delta"])
        next_field = signed_field(plane_points(*np.meshgrid(axis, axis), center, e), depth + 1, delta).reshape(len(axis), len(axis))
        xy = coordinates(pulled, center, e)
        axes[row, 0].contour(axis, axis, grid, [0], colors="#397aa8", linewidths=0.6)
        axes[row, 0].contour(axis, axis, next_field, [0], colors="#d1d7dd", linewidths=0.6)
        axes[row, 0].scatter(xy[:, 0], xy[:, 1], s=1, color="#d75a3e", alpha=0.5)
        axes[row, 0].plot(0, 0, "*", color="black", ms=10)
        axes[row, 0].set(title=f"δ = {delta:g}: blue N={depth}; grey N={depth+1}; red inverse image",
                         xlabel="Displacement along X", ylabel="Displacement in transverse plane")
        axes[row, 0].set_aspect("equal")
        values = signed_field(pulled, depth + 1, delta)
        _, k, _ = inverse_branch(roots)
        predicted = -delta * (1 - 1 / k)
        axes[row, 1].scatter(predicted, values, s=4, alpha=0.35, color="#397aa8")
        if delta:
            bounds = [float(predicted.min()), float(predicted.max())]
            axes[row, 1].plot(bounds, bounds, color="#d75a3e", linewidth=1)
        axes[row, 1].set(title="Actual shell expression at transported wall points",
                         xlabel="Predicted −δ(1−1/k)", ylabel="Measured signed field at N+1")
    fig.suptitle("A native return transports walls across depths only when the shell offset transforms too\n"
                 "Actual finite Pseudo-Kleinian/Menger field, 2D section in the marked branch's rotation plane", fontsize=12)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "evidence")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = [transport_case(11, delta) for delta in [0., BASE.shell_offset]]
    chains = wall_chains(cases)
    local_return = orbit_probe()
    report = {"scope": "Float64 finite formula, not a proof of rendering/clearance or visible perceptual salience.",
              "formula_source": "../fractal-family-screening/pseudo.glsl",
              "section": {"extent": 0.3, "resolution": 401, "root_bisection_iterations": 42},
              "transport": [case[0] for case in cases], "local_return": local_return, "wall_chains": chains}
    (args.out / "visible_recursion.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plot_transport(cases, args.out / "shell_transport.png")
    plot_wall_chains(chains, args.out / "wall_return_convergence.png")
    print(json.dumps({"transport": [case[0] for case in cases],
                      "local_return": {k: v for k, v in local_return.items() if k != "orbits"}}, indent=2))


if __name__ == "__main__":
    main()
