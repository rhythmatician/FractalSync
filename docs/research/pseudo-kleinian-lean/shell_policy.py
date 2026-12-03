"""Compare fixed-world and coherent terminal shell offsets for issue #283.

SPDX-License-Identifier: GPL-3.0-only
Offline experiment; no runtime or training imports. The reference shader files
remain untouched. The terminal variant changes only the final signed expression
to (0.5 * terminal - epsilon) / accumulated_scale. See SHELL_EXPERIMENT.md.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from typing import Literal, TypedDict, cast

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from render_visible_recursion import uniforms
from visible_recursion import (BASE, Array, Quantiles, TraceReport, inverse_branch,
                               mark, plane_points, quantiles, signed_field, trace)

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "fractal-family-screening"
sys.path.insert(0, str(SOURCE))
from native import Renderer, UniformValue

Policy = Literal["fixed", "zero", "terminal"]


class Coverage(TypedDict):
    positive_hit: float
    background: float
    unresolved: float
    invalid: float
    zero_distance_hit: float
    median_hit_depth: float | None
    p95_steps: float


class CalibrationSample(TypedDict):
    epsilon: float
    stage: str
    coverage: Coverage


class Calibration(TypedDict):
    width: int
    height: int
    baseline: Coverage
    samples: list[CalibrationSample]
    selected_epsilon: float
    selected_coverage: Coverage
    absolute_coverage_error: float
    selection_rule: str
    renderer: dict[str, str]
    fixed_field_sha256: str
    terminal_field_sha256: str


class Detail(TypedDict):
    lag_pixels: int
    pair_count: int
    depth_relative_median: float
    depth_relative_p95: float
    depth_relative_over_1pct: float
    normal_angle_median_degrees: float
    normal_angle_p95_degrees: float
    normal_angle_over_10deg: float


class Comparison(TypedDict):
    common_positive_hit: float
    hit_mask_disagreement: float
    relative_depth_change: Quantiles
    common_hits_depth_change_over_1pct: float


class ViewRecord(TypedDict):
    view: str
    depth: int
    policy: Policy
    terminal_epsilon: float
    translation_x: float
    translation_transverse: float
    coverage: Coverage
    invalid_hit_normals: float
    eye_abs_field: float
    detail_own_foreground: list[Detail]


class ChainPoint(TypedDict):
    depth: int
    point: list[float]
    distance_from_numerical_mark: float
    abs_field: float
    trace: TraceReport
    next_step_admissible: bool | None
    next_step_scale: float | None


@dataclass
class Rendered:
    record: ViewRecord
    image: Image.Image
    diagnostic: NDArray[np.float32]
    normals: NDArray[np.float32]


@dataclass(frozen=True)
class View:
    name: str
    depth: int
    along_x: float = 0.
    along_transverse: float = 0.


VIEWS = [View("reference", 11), View("depth12", 12), View("depth15", 15),
         View("camera_x", 11, along_x=.025),
         View("camera_transverse", 11, along_transverse=.025)]


def formula_source(policy: Policy) -> str:
    source = (SOURCE / "pseudo.glsl").read_text()
    if policy == "terminal":
        old = "return abs(0.5 * pkMenger(p - PK_Offset) / derivative - PK_DEoffset);"
        new = "return abs((0.5 * pkMenger(p - PK_Offset) - PK_TerminalOffset) / derivative);"
        assert source.count(old) == 1
        source = "uniform float PK_TerminalOffset;\n" + source.replace(old, new)
    return source


def scene_source(policy: Policy, refined: bool = False) -> str:
    source = (SOURCE / "scene.frag").read_text().replace("/* FORMULA */", formula_source(policy))
    # A new output mode exposes the existing field normal. Beauty/march formulas
    # are otherwise unchanged in both policies.
    marker = "if(dot(n,rd)>0.) n=-n;"
    assert source.count(marker) == 1
    source = source.replace(marker, marker + "\n        if(uMode==5) {fragColor=vec4(n,invalidNormal?2.:1.);return;}")
    marker = "if(uMode==4) {"
    assert source.count(marker) == 1
    source = source.replace(marker, "if(uMode==5) {fragColor=vec4(0.);return;}\n    " + marker)
    if refined:
        marker = "t*FOV/uResolution.y*.5"
        assert source.count(marker) == 1
        source = source.replace(marker, "t*FOV/uResolution.y*.25")
    return source


def values_for(width: int, height: int, view: View, policy: Policy, epsilon: float,
               refined: bool = False) -> dict[str, UniformValue]:
    values = uniforms(width, height, view.depth, BASE.shell_offset if policy == "fixed" else 0.)
    center, _, _, e = mark()
    normal = np.cross(np.array([1., 0., 0.]), e)
    translation = view.along_x * np.array([1., 0., 0.]) + view.along_transverse * e
    values.update(Eye=center + .1 * normal + translation, Target=center + translation,
                  PK_TerminalOffset=epsilon)
    if refined:
        values.update(uStepScale=.35, uMinEpsilon=2.5e-8, uMaxSteps=1024)
    return values


def coverage(data: NDArray[np.float32]) -> Coverage:
    distance, status = data[:, :, 0], data[:, :, 2]
    good = (status == 1) & (distance > 0)
    return {"positive_hit": float(good.mean()), "background": float((status == 2).mean()),
            "unresolved": float((status == 0).mean()), "invalid": float((status < 0).mean()),
            "zero_distance_hit": float(((status == 1) & (distance <= 0)).mean()),
            "median_hit_depth": float(np.median(distance[good])) if good.any() else None,
            "p95_steps": float(np.quantile(data[:, :, 1], .95))}


def usable(sample: CalibrationSample) -> bool:
    c = sample["coverage"]
    return c["unresolved"] + c["invalid"] <= .02 and c["zero_distance_hit"] == 0


def calibrate(out: Path) -> Calibration:
    width, height = 320, 216
    view = VIEWS[0]
    samples: list[CalibrationSample] = []
    with Renderer(width, height, scene_source("fixed")) as reference:
        values = values_for(width, height, view, "fixed", 0.)
        values["uMode"] = 1
        target = coverage(reference.render_float(values))
    target_hit = target["positive_hit"]
    with Renderer(width, height, scene_source("terminal")) as candidate:
        renderer_info = candidate.info

        def measure(epsilon: float, stage: str) -> None:
            if any(abs(s["epsilon"] - epsilon) < 1e-14 for s in samples):
                return
            values = values_for(width, height, view, "terminal", epsilon)
            values["uMode"] = 1
            sample: CalibrationSample = {"epsilon": float(epsilon), "stage": stage,
                                         "coverage": coverage(candidate.render_float(values))}
            samples.append(sample)
            (out / "shell_policy_calibration_progress.json").write_text(
                json.dumps({"baseline": target, "samples": samples}, indent=2) + "\n")
            print(json.dumps(sample), flush=True)

        for epsilon in [0., .001, .002, .004, .008, .016, .032, .064, .128, .256, .512, 1.024]:
            measure(epsilon, "coarse")
        for level in range(2):
            eligible = [s for s in samples if usable(s)]
            best = min(eligible, key=lambda s: (abs(s["coverage"]["positive_hit"] - target_hit), s["epsilon"]))
            ordered = sorted(samples, key=lambda s: s["epsilon"])
            index = ordered.index(best)
            lo = ordered[max(0, index - 1)]["epsilon"]
            hi = ordered[min(len(ordered) - 1, index + 1)]["epsilon"]
            for epsilon in np.linspace(lo, hi, 7):
                measure(float(epsilon), f"refine{level+1}")
    best = min((s for s in samples if usable(s)),
               key=lambda s: (abs(s["coverage"]["positive_hit"] - target_hit), s["epsilon"]))
    result: Calibration = {"width": width, "height": height, "baseline": target, "samples": samples,
              "selected_epsilon": best["epsilon"], "selected_coverage": best["coverage"],
              "absolute_coverage_error": abs(best["coverage"]["positive_hit"] - target_hit),
              "selection_rule": "Smallest absolute coverage error among usable sampled candidates, epsilon breaks ties; no detail or visual-score selection.",
              "renderer": renderer_info,
              "fixed_field_sha256": hashlib.sha256(formula_source("fixed").encode()).hexdigest(),
              "terminal_field_sha256": hashlib.sha256(formula_source("terminal").encode()).hexdigest()}
    (out / "shell_policy_calibration.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"selected_epsilon": best["epsilon"], "baseline": target,
                      "selected_coverage": best["coverage"]}), flush=True)
    return result


def orbit_scale(points: Array, depth: int) -> Array:
    """The original stage product, separate from the changed terminal policy."""
    z = np.asarray(points, dtype=float).reshape(-1, 3).copy()
    scale = np.ones(len(z))
    for _ in range(depth):
        active = np.max(np.abs(z), axis=1) < 60
        if not np.any(active):
            break
        folded = 2 * np.clip(z[active], -BASE.csize, BASE.csize) - z[active]
        k = np.maximum(BASE.size / np.maximum(np.sum(folded * folded, axis=1), 1e-30), 1)
        z[active] = k[:, None] * folded + BASE.constant
        scale[active] *= k
    return scale


def terminal_field(points: Array, depth: int, epsilon: float) -> Array:
    return signed_field(points, depth, 0.) - epsilon / orbit_scale(points, depth)


def positive_hit(data: NDArray[np.float32]) -> NDArray[np.bool_]:
    return (data[:, :, 2] == 1) & (data[:, :, 0] > 0)


def detail_metrics(data: NDArray[np.float32], normals: NDArray[np.float32],
                   mask: NDArray[np.bool_]) -> list[Detail]:
    """Horizontal/vertical pairs with every intervening pixel in the mask.

    These are apparent depth/normal variation, not fractal dimension or visual
    quality. Common-foreground calls use exactly the same pairs for both fields.
    """
    result: list[Detail] = []
    mask = mask & (normals[:, :, 3] == 1)
    depth = data[:, :, 0].astype(float)
    n = normals[:, :, :3].astype(float)
    for lag in [1, 2, 4]:
        relative_parts: list[Array] = []
        angle_parts: list[Array] = []
        for axis in [0, 1]:
            size = mask.shape[axis] - lag
            indices = np.arange(size)
            pair = np.ones(np.take(mask, indices, axis=axis).shape, dtype=bool)
            for shift in range(lag + 1):
                pair &= np.take(mask, indices + shift, axis=axis)
            a, b = np.take(depth, indices, axis=axis), np.take(depth, indices + lag, axis=axis)
            na, nb = np.take(n, indices, axis=axis), np.take(n, indices + lag, axis=axis)
            relative_parts.append((2 * np.abs(a[pair] - b[pair]) / (a[pair] + b[pair])))
            dot = np.sum(na * nb, axis=-1)
            angle_parts.append(np.degrees(np.arccos(np.clip(dot[pair], -1., 1.))))
        relative, angles = np.concatenate(relative_parts), np.concatenate(angle_parts)
        assert len(relative) > 0
        result.append({"lag_pixels": lag, "pair_count": int(len(relative)),
                       "depth_relative_median": float(np.median(relative)),
                       "depth_relative_p95": float(np.quantile(relative, .95)),
                       "depth_relative_over_1pct": float((relative > .01).mean()),
                       "normal_angle_median_degrees": float(np.median(angles)),
                       "normal_angle_p95_degrees": float(np.quantile(angles, .95)),
                       "normal_angle_over_10deg": float((angles > 10.).mean())})
    return result


def compare_depth(a: NDArray[np.float32], b: NDArray[np.float32]) -> Comparison:
    ah, bh = positive_hit(a), positive_hit(b)
    both = ah & bh
    relative = np.abs(b[:, :, 0][both].astype(float) - a[:, :, 0][both]) / a[:, :, 0][both]
    return {"common_positive_hit": float(both.mean()),
            "hit_mask_disagreement": float((ah != bh).mean()),
            "relative_depth_change": quantiles(relative),
            "common_hits_depth_change_over_1pct": float((relative > .01).mean())}


def render_view(renderer: Renderer, view: View, policy: Policy, epsilon: float,
                refined: bool = False) -> Rendered:
    values = values_for(renderer.width, renderer.height, view, policy, epsilon, refined)
    values["uMode"] = 1
    diagnostic = renderer.render_float(values)
    values["uMode"] = 5
    normals = renderer.render_float(values)
    values["uMode"] = 0
    image = Image.fromarray(renderer.render(values))
    values["uMode"] = 3
    eye_field = float(renderer.render_float(values)[0, 0, 0])
    record: ViewRecord = {"view": view.name, "depth": view.depth, "policy": policy,
                          "terminal_epsilon": epsilon if policy == "terminal" else 0.,
                          "translation_x": view.along_x,
                          "translation_transverse": view.along_transverse,
                          "coverage": coverage(diagnostic),
                          "invalid_hit_normals": float((normals[:, :, 3] == 2).mean()),
                          "eye_abs_field": eye_field,
                          "detail_own_foreground": detail_metrics(diagnostic, normals, positive_hit(diagnostic))}
    print(json.dumps({"view": view.name, "policy": policy, "refined": refined,
                      "coverage": record["coverage"]}), flush=True)
    return Rendered(record, image, diagnostic, normals)


def contact_sheet(out: Path, views: list[Rendered], columns: int, title: str,
                  subtitle: str, filename: str, refined_start: int | None = None) -> None:
    width, height = views[0].image.size
    rows = (len(views) + columns - 1) // columns
    sheet = Image.new("RGB", (width * columns, 72 + rows * (height + 52)), (18, 24, 31))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    draw.text((12, 8), title, fill=(235, 240, 244), font=font)
    draw.text((12, 36), subtitle, fill=(175, 191, 202), font=small)
    for i, view in enumerate(views):
        x, y = i % columns * width, 72 + i // columns * (height + 52)
        sheet.paste(view.image, (x, y))
        r = view.record
        label = {"fixed": "Fixed world δ=0.00262", "zero": "Zero offset",
                 "terminal": f"Terminal ε={r['terminal_epsilon']:.7f}"}[r["policy"]]
        prefix = "Refined; " if refined_start is not None and i >= refined_start else ""
        draw.text((x+8, y+height+4), f"{prefix}{r['view']}, N={r['depth']}", fill=(225, 232, 238), font=small)
        draw.text((x+8, y+height+27), f"{label}; foreground {r['coverage']['positive_hit']:.2%}",
                  fill=(225, 232, 238), font=small)
    sheet.save(out / filename)


def terminal_roots(depth: int, epsilon: float) -> tuple[Array, Array, Array, int, Quantiles]:
    center, _, _, e = mark()
    axis = np.linspace(-.3, .3, 401)
    u, v = np.meshgrid(axis, axis)
    grid = terminal_field(plane_points(u, v, center, e), depth, epsilon).reshape(401, 401)
    edges = np.argwhere(grid[:, :-1] * grid[:, 1:] < 0)
    lo, hi = axis[edges[:, 1]].copy(), axis[edges[:, 1]+1].copy()
    vs = axis[edges[:, 0]]
    flo = grid[edges[:, 0], edges[:, 1]]
    for _ in range(42):
        mid = (lo + hi) * .5
        fm = terminal_field(plane_points(mid, vs, center, e), depth, epsilon)
        same = (fm > 0) == (flo > 0)
        lo, flo = np.where(same, mid, lo), np.where(same, fm, flo)
        hi = np.where(same, hi, mid)
    roots = plane_points((lo+hi)*.5, vs, center, e)
    residual = np.abs(terminal_field(roots, depth, epsilon))
    # Finite bailout formulas can in principle have sign jumps; do not count
    # bisections as wall roots unless their actual residual is small.
    good = residual < 2e-12
    return roots[good], axis, grid, int((~good).sum()), quantiles(residual)


def transport(out: Path, epsilon: float) -> dict:
    roots, axis, source_grid, failed_roots, all_residuals = terminal_roots(11, epsilon)
    pulled, k, valid = inverse_branch(roots)
    source, pulled, k = roots[valid], pulled[valid], k[valid]
    before = terminal_field(source, 11, epsilon)
    after = terminal_field(pulled, 12, epsilon)
    folded = 2 * np.clip(pulled, -BASE.csize, BASE.csize) - pulled
    actual_k = np.maximum(BASE.size / np.maximum(np.sum(folded * folded, axis=1), 1e-30), 1)
    actual_forward = actual_k[:, None] * folded + BASE.constant
    roundtrip = np.linalg.norm(actual_forward - source, axis=1)
    assert np.max(np.abs(before)) < 2e-12
    assert np.max(np.abs(after - before / k)) < 2e-12
    assert roundtrip.max() < 2e-12
    center, k0, _, e = mark()
    seed = source[np.argmin(np.linalg.norm(source-center, axis=1))]
    point = seed[None, :].copy()
    chain: list[ChainPoint] = []
    for j in range(21):
        value = float(terminal_field(point, 11+j, epsilon)[0])
        chain.append({"depth": 11+j, "point": point[0].tolist(), "abs_field": abs(value),
                      "distance_from_numerical_mark": float(np.linalg.norm(point[0]-center)),
                      "trace": trace(point, 11+j),
                      "next_step_admissible": None, "next_step_scale": None})
        if j < 20:
            point, stepk, admitted = inverse_branch(point)
            chain[-1].update(next_step_admissible=bool(admitted[0]), next_step_scale=float(stepk[0]))
    result = {"epsilon": epsilon, "source_depth": 11, "target_depth": 12,
              "sample_grid": {"resolution": 401, "plane_half_extent": .3, "bisection_steps": 42},
              "source_root_count": int(len(roots)), "rejected_sign_jumps": failed_roots,
              "all_bisection_abs_residual": all_residuals,
              "admissible_pulled_roots": int(valid.sum()),
              "source_abs_field": quantiles(np.abs(before)),
              "transport_identity_abs_error": quantiles(np.abs(after-before/k)),
              "next_depth_abs_field": quantiles(np.abs(after)),
              "same_depth_abs_field": quantiles(np.abs(terminal_field(pulled, 11, epsilon))),
              "inverse_forward_roundtrip": quantiles(roundtrip),
              "inverse_forward_scale_max_error": float(np.abs(actual_k-k).max()),
              "scale_quantiles": quantiles(k),
              "minimum_x_fold_margin": float(np.min(pulled[:, 0]-BASE.csize[0])),
              "minimum_yz_fold_margin": float(np.min(BASE.csize[1:]-np.abs(pulled[:, 1:]))),
              "minimum_multiplier_margin": float(np.min(k-1)),
              "source_trace": trace(source, 11), "target_trace": trace(pulled, 12),
              "nearest_seed_chain": chain,
              "chain_summary": {
                  "seed_radius_from_numerical_mark": chain[0]["distance_from_numerical_mark"],
                  "maximum_radius_from_numerical_mark": max(s["distance_from_numerical_mark"] for s in chain),
                  "final_radius_from_numerical_mark": chain[-1]["distance_from_numerical_mark"],
                  "all_20_inverse_steps_admissible": all(s["next_step_admissible"] is True for s in chain[:-1]),
                  "maximum_abs_field": max(s["abs_field"] for s in chain),
                  "inside_radius_0_04_about_numerical_mark": all(s["distance_from_numerical_mark"] < .04 for s in chain)},
              "mark_multiplier": k0}
    (out / "shell_policy_transport.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")

    u, v = np.meshgrid(axis, axis)
    target_grid = terminal_field(plane_points(u, v, center, e), 12, epsilon).reshape(401, 401)
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.2), constrained_layout=True)
    for ax, grid, depth in zip(axs, [source_grid, target_grid], [11, 12]):
        ax.contour(axis, axis, grid, levels=[0], colors=["#445c70"], linewidths=.75)
        ax.set(xlabel="x displacement from marked point", ylabel="transverse displacement",
               title=f"Terminal ε={epsilon:.7f}; N={depth}", xlim=(-.3,.3), ylim=(-.3,.3), aspect="equal")
    delta = pulled-center
    axs[1].scatter(delta[:,0], delta@e, s=2, color="#d66736", alpha=.7, label="Admissible inverse images of N=11 roots")
    axs[1].legend(fontsize=8, loc="lower left")
    fig.suptitle("Exact branch transport changes outer depth: N → N+1\nFinite signed zero contours on the marked rotation plane")
    fig.savefig(out / "shell_policy_transport.png", dpi=160)
    plt.close(fig)
    return result


def shader_probe(epsilon: float) -> dict:
    source = "#version 330 core\nout vec4 fragColor;\nvec4 orbitTrap;\n" + formula_source("terminal") + """
uniform vec3 probeCenter, probeTransverse;
void main() {
    vec2 uv = (2.0 * gl_FragCoord.xy - vec2(64.0)) / 64.0;
    vec3 p = probeCenter + .3 * (vec3(uv.x,0.0,0.0) + uv.y * probeTransverse);
    fragColor = vec4(DE(p));
}
"""
    center, _, _, e = mark()
    axis = (2 * (np.arange(64)+.5)-64)/64
    u, v = np.meshgrid(axis, axis[::-1])
    points = plane_points(.3*u, .3*v, center, e)
    with Renderer(64, 64, source) as renderer:
        values = values_for(64, 64, VIEWS[0], "terminal", epsilon)
        values.update(probeCenter=center, probeTransverse=e)
        gpu = renderer.render_float(values)[:,:,0].reshape(-1).astype(float)
    cpu = np.abs(terminal_field(points, 11, epsilon))
    error = np.abs(gpu-cpu)
    assert np.isfinite(gpu).all() and np.isfinite(cpu).all()
    assert error.max() < 1e-4
    return {"samples": 4096, "comparison": "Modified terminal GLSL float32 unsigned DE vs NumPy float64",
            "absolute_error": quantiles(error), "all_finite": True}


def evaluate(out: Path, calibration: Calibration) -> None:
    width, height = 480, 320
    epsilon = calibration["selected_epsilon"]
    rendered: dict[tuple[str, Policy], Rendered] = {}
    records: list[ViewRecord] = []
    policies: list[Policy] = ["fixed", "zero", "terminal"]
    # One renderer at a time avoids context-lifetime interference in EGL.
    for policy in policies:
        with Renderer(width, height, scene_source(policy)) as renderer:
            renderer_info = renderer.info
            for view in VIEWS:
                value = render_view(renderer, view, policy, epsilon)
                rendered[view.name, policy] = value
                records.append(value.record)
                (out / "shell_policy_views_progress.json").write_text(json.dumps(records, indent=2)+"\n")
                if view.name == "reference":
                    value.image.save(out / f"shell_policy_reference_{policy}.png")
    ordered = [rendered[view.name, policy] for view in VIEWS for policy in policies]
    contact_sheet(out, ordered, 3, "D terminal shell experiment: registered views and unchanged shading",
                  "Columns: fixed world offset / zero offset / calibrated terminal offset. ε fixed across every view.",
                  "shell_policy_contact_sheet.png")
    comparisons: list[dict] = []
    for view in VIEWS:
        baseline, candidate = rendered[view.name, "fixed"], rendered[view.name, "terminal"]
        common = positive_hit(baseline.diagnostic) & positive_hit(candidate.diagnostic)
        common &= (baseline.normals[:,:,3] == 1) & (candidate.normals[:,:,3] == 1)
        comparisons.append({"view": view.name,
                            "fixed_vs_terminal": compare_depth(baseline.diagnostic, candidate.diagnostic),
                            "fixed_common_foreground_detail": detail_metrics(baseline.diagnostic, baseline.normals, common),
                            "terminal_common_foreground_detail": detail_metrics(candidate.diagnostic, candidate.normals, common)})
    depth_changes: list[dict] = []
    for policy in policies:
        base = rendered["reference", policy].diagnostic
        for target in ["depth12", "depth15"]:
            depth_changes.append({"policy": policy, "target": target,
                                  "comparison": compare_depth(base, rendered[target, policy].diagnostic)})
    refined: list[Rendered] = []
    refinement_records: list[dict] = []
    for policy in ["fixed", "terminal"]:
        typed_policy = cast(Policy, policy)
        with Renderer(width, height, scene_source(typed_policy, refined=True)) as renderer:
            value = render_view(renderer, VIEWS[0], typed_policy, epsilon, refined=True)
            refined.append(value)
            refinement_records.append({"policy": policy, "refined": value.record,
                                       "standard_vs_refined": compare_depth(rendered["reference", typed_policy].diagnostic,
                                                                             value.diagnostic)})
    refinement_common = positive_hit(refined[0].diagnostic) & positive_hit(refined[1].diagnostic)
    refinement_common &= (refined[0].normals[:,:,3] == 1) & (refined[1].normals[:,:,3] == 1)
    refinement_detail = {"fixed": detail_metrics(refined[0].diagnostic, refined[0].normals, refinement_common),
                         "terminal": detail_metrics(refined[1].diagnostic, refined[1].normals, refinement_common)}
    contact_sheet(out, [rendered["reference","fixed"], rendered["reference","terminal"]]+refined,
                  2, "One tighter-march check at the reference camera",
                  "Top: step 0.60, pixel factor 0.5. Bottom: step 0.35, pixel factor 0.25, 1024 steps.",
                  "shell_policy_refinement.png", refined_start=2)
    transported = transport(out, epsilon)
    probe = shader_probe(epsilon)
    result = {"width": width, "height": height, "terminal_epsilon": epsilon,
              "calibration_resolution": [calibration["width"], calibration["height"]],
              "renderer": renderer_info,
              "scene_sha256": {policy: hashlib.sha256(scene_source(policy).encode()).hexdigest() for policy in policies},
              "refined_scene_sha256": {policy: hashlib.sha256(scene_source(cast(Policy, policy), True).encode()).hexdigest()
                                       for policy in ["fixed", "terminal"]},
              "views": records, "fixed_vs_terminal": comparisons,
              "fixed_camera_depth_changes": depth_changes,
              "refinement": refinement_records, "refined_common_foreground_detail": refinement_detail,
              "shader_numpy_check": probe,
              "transport_summary": {key: transported[key] for key in ["source_root_count", "admissible_pulled_roots",
                                                                      "transport_identity_abs_error", "next_depth_abs_field"]},
              "detail_definition": "Horizontal/vertical pixel pairs at lags 1,2,4; all intervening pixels must be positive hits with valid field normals. Depth variation=2*abs(t1-t2)/(t1+t2); normal variation=acos(dot(n1,n2)). Common foreground uses the identical mask for both policies. These are finite apparent variation proxies, not visual quality or fractal dimension.",
              "scope": "One preset and three orientations-identical camera locations. Approximate unsigned field march; neither field is a certified distance bound. No performance or universal-detail conclusion."}
    (out / "shell_policy_results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"epsilon": epsilon, "shader_probe": probe,
                      "transport_identity": transported["transport_identity_abs_error"]}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "evidence")
    parser.add_argument("--stage", choices=["calibrate", "evaluate", "all"], default="all")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage in ["calibrate", "all"]:
        calibration = calibrate(args.out)
    else:
        calibration = cast(Calibration, json.loads((args.out / "shell_policy_calibration.json").read_text()))
    if args.stage in ["evaluate", "all"]:
        evaluate(args.out, calibration)


if __name__ == "__main__":
    main()
