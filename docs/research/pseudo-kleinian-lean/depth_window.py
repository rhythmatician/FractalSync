"""Finite-depth-window union pilot for issue #283.

SPDX-License-Identifier: GPL-3.0-only
Offline only. Each selected terminal field shares one outer orbit. A window
contains depths N through N+w inclusive, restricted to stages actually executed.
No field is evaluated at depth zero. Missing stages are reported separately;
the exact full-window identity is not claimed across a bailout.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from shell_policy import (SOURCE, VIEWS, Coverage, Detail, Renderer, View,
                          UniformValue, coverage, detail_metrics, positive_hit,
                          compare_depth, formula_source, render_view, scene_source, values_for)
from visible_recursion import mark, plane_points, quantiles, signed_field, trace

HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Window:
    start: int
    width: int
    epsilon: float = 0.

    def __post_init__(self) -> None:
        if self.start < 1 or self.width < 0 or self.start+self.width > 32:
            raise ValueError("Window must lie in executed shader depths 1..32")


class StageCounts(TypedDict):
    full_window_at_last_evaluation: float
    partial_window_at_last_evaluation: float
    no_candidate_at_last_evaluation: float
    positive_hits_with_full_window: float
    positive_hits_with_partial_window: float
    positive_hits_with_no_candidate: float
    background_with_no_candidate: float
    min_executed_depth_at_hits: int | None
    max_executed_depth_at_hits: int | None


class WindowRecord(TypedDict):
    view: str
    translation_x: float
    translation_transverse: float
    start_depth: int
    width: int
    end_depth: int
    terminal_epsilon: float
    coverage: Coverage
    stage_counts: StageCounts
    invalid_hit_normals: float
    detail_own_foreground: list[Detail]


@dataclass
class WindowRender:
    record: WindowRecord
    image: Image.Image
    diagnostic: NDArray[np.float32]
    normals: NDArray[np.float32]


def window_formula() -> str:
    original = (SOURCE / "pseudo.glsl").read_text()
    prefix, _ = original.split("float pseudoKleinianDE(vec3 p) {", 1)
    return prefix + """
uniform int PK_WindowWidth;
uniform float PK_TerminalOffset;
int windowStageCount, windowExecutedDepth;

float pseudoKleinianDE(vec3 p) {
    float derivative = 1.0;
    float distance = 1e20;
    vec3 a = abs(p);
    float radius = max(a.x, max(a.y, a.z));
    pkOrbitTrap = vec4(1e20);
    windowStageCount = 0;
    windowExecutedDepth = 0;
    for (int i = 0; i < 32; ++i) {
        if (i >= PK_MI + PK_WindowWidth || radius >= 60.0) break;
        p = 2.0 * clamp(p, -PK_CSize, PK_CSize) - p;
        float radiusSquared = max(dot(p,p), 1e-30);
        float k = max(PK_Size / radiusSquared, 1.0);
        p *= k;
        derivative *= k;
        p += PK_C;
        a = abs(p);
        radius = max(a.x, max(a.y, a.z));
        if (i < PK_ColorIterations) pkOrbitTrap = min(pkOrbitTrap, abs(vec4(p, radius)));
        windowExecutedDepth = i + 1;
        if (i + 1 >= PK_MI) {
            float candidate = abs((0.5 * pkMenger(p - PK_Offset)
                                   - PK_TerminalOffset) / derivative);
            distance = windowStageCount == 0 ? candidate : min(distance, candidate);
            ++windowStageCount;
        }
    }
    // An empty executed window has no candidate surface, not a depth-zero plane.
    // Its 1e20 sentinel and missing-stage count are visible in diagnostics.
    return distance;
}

float DE(vec3 p){float d=pseudoKleinianDE(p);orbitTrap=pkOrbitTrap;return d;}
"""


def window_scene(refined: bool = False) -> str:
    source = (SOURCE / "scene.frag").read_text().replace("/* FORMULA */", window_formula())
    marker = "if(dot(n,rd)>0.) n=-n;"
    assert source.count(marker) == 1
    source = source.replace(marker, marker + "\n        if(uMode==5) {fragColor=vec4(n,invalidNormal?2.:1.);return;}")
    marker = "if(uMode==4) {"
    assert source.count(marker) == 1
    source = source.replace(marker, "if(uMode==5) {fragColor=vec4(0.);return;}\n    " + marker)
    marker = "if(uMode==1) {"
    assert source.count(marker) == 1
    source = source.replace(marker, "if(uMode==6) {fragColor=vec4(float(windowStageCount),float(windowExecutedDepth),float(status),d);return;}\n    " + marker)
    if refined:
        marker = "t*FOV/uResolution.y*.5"
        assert source.count(marker) == 1
        source = source.replace(marker, "t*FOV/uResolution.y*.25")
    return source


def window_values(width: int, height: int, window: Window, refined: bool = False,
                  view: View = VIEWS[0]) -> dict[str, UniformValue]:
    values = values_for(width, height, view, "zero", window.epsilon, refined)
    values.update(PK_MI=window.start, PK_WindowWidth=window.width,
                  PK_TerminalOffset=window.epsilon)
    return values


def render_window(renderer: Renderer, window: Window, refined: bool = False,
                  view: View = VIEWS[0]) -> WindowRender:
    values = window_values(renderer.width, renderer.height, window, refined, view)
    values["uMode"] = 1
    diagnostic = renderer.render_float(values)
    values["uMode"] = 6
    stages = renderer.render_float(values)
    values["uMode"] = 5
    normals = renderer.render_float(values)
    values["uMode"] = 0
    image = Image.fromarray(renderer.render(values))
    hits = positive_hit(diagnostic)
    counts, executed = stages[:,:,0], stages[:,:,1]
    full, partial, empty = counts == window.width+1, (counts > 0) & (counts < window.width+1), counts == 0
    stage_counts: StageCounts = {
        "full_window_at_last_evaluation": float(full.mean()),
        "partial_window_at_last_evaluation": float(partial.mean()),
        "no_candidate_at_last_evaluation": float(empty.mean()),
        "positive_hits_with_full_window": float((hits & full).mean()),
        "positive_hits_with_partial_window": float((hits & partial).mean()),
        "positive_hits_with_no_candidate": float((hits & empty).mean()),
        "background_with_no_candidate": float(((diagnostic[:,:,2] == 2) & empty).mean()),
        "min_executed_depth_at_hits": int(executed[hits].min()) if hits.any() else None,
        "max_executed_depth_at_hits": int(executed[hits].max()) if hits.any() else None}
    record: WindowRecord = {"view": view.name, "translation_x": view.along_x,
                            "translation_transverse": view.along_transverse,
                            "start_depth": window.start, "width": window.width,
                            "end_depth": window.start+window.width,
                            "terminal_epsilon": window.epsilon,
                            "coverage": coverage(diagnostic), "stage_counts": stage_counts,
                            "invalid_hit_normals": float((normals[:,:,3] == 2).mean()),
                            "detail_own_foreground": detail_metrics(diagnostic, normals, hits)
                            if (hits & (normals[:,:,3] == 1)).any() else []}
    print(json.dumps(record), flush=True)
    return WindowRender(record, image, diagnostic, normals)


def pilot(out: Path) -> None:
    width, height = 320, 216
    with Renderer(width, height, scene_source("fixed")) as renderer:
        baseline = render_view(renderer, VIEWS[0], "fixed", 0.)
    results: list[WindowRender] = []
    with Renderer(width, height, window_scene()) as renderer:
        renderer_info = renderer.info
        for window_width in [0, 1, 2, 3, 5]:
            value = render_window(renderer, Window(11, window_width))
            results.append(value)
            value.image.save(out / f"depth_window_pilot_w{window_width}.png")
            (out / "depth_window_pilot_progress.json").write_text(
                json.dumps([r.record for r in results], indent=2)+"\n")
    baseline.image.save(out / "depth_window_pilot_fixed.png")
    sheet = Image.new("RGB", (width*2, 64+(height+46)*3), (18,24,31))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    draw.text((9,8), "Finite depth windows: same reference camera and shading", font=font, fill=(235,240,244))
    draw.text((9,34), "Zero offset in every window; original march settings; 320×216", font=small, fill=(175,191,202))
    panels = [(baseline.image, "Fixed-world δ=0.00262; N=11", baseline.record["coverage"]["positive_hit"])]
    panels += [(r.image, f"Zero-offset depths 11..{r.record['end_depth']} (w={r.record['width']})",
                r.record["coverage"]["positive_hit"]) for r in results]
    for index, (image, title, hit) in enumerate(panels):
        x,y=index%2*width,64+index//2*(height+46)
        sheet.paste(image,(x,y))
        draw.text((x+8,y+height+4),title,font=small,fill=(225,232,238))
        draw.text((x+8,y+height+24),f"Foreground {hit:.3%}",font=small,fill=(225,232,238))
    sheet.save(out / "depth_window_pilot_contact_sheet.png")
    common_comparisons = []
    for value in results:
        common = positive_hit(baseline.diagnostic) & positive_hit(value.diagnostic)
        common &= (baseline.normals[:,:,3] == 1) & (value.normals[:,:,3] == 1)
        common_comparisons.append({"width": value.record["width"],
                                   "common_foreground": float(common.mean()),
                                   "fixed_detail": detail_metrics(baseline.diagnostic, baseline.normals, common),
                                   "window_detail": detail_metrics(value.diagnostic, value.normals, common)})
    report = {"width": width, "height": height, "renderer": renderer_info,
              "baseline": baseline.record, "windows": [r.record for r in results],
              "common_foreground_detail": common_comparisons,
              "scene_sha256": hashlib.sha256(window_scene().encode()).hexdigest(),
              "formula_sha256": hashlib.sha256(window_formula().encode()).hexdigest(),
              "window_semantics": "min unsigned terminal field over executed depths N..N+w inclusive; one shared outer orbit, no depth-zero layer. Empty executed window returns 1e20 and is counted separately; partial windows are flagged. Exact full-window covariance requires every requested stage.",
              "scope": "Small reference-camera pilot; neither field is a certified distance bound; no target-GPU timing."}
    (out / "depth_window_pilot.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


def field_probe() -> dict:
    probe_main = """
uniform vec3 probeCenter, probeTransverse;
void main() {
    vec2 uv = (2.0 * gl_FragCoord.xy - vec2(64.0)) / 64.0;
    vec3 p = probeCenter + .3 * (vec3(uv.x,0.0,0.0) + uv.y * probeTransverse);
    float d = DE(p);
    PROBE_OUTPUT
}
"""
    prefix = "#version 330 core\nout vec4 fragColor;\nvec4 orbitTrap;\n"
    shader = prefix + window_formula() + probe_main.replace(
        "PROBE_OUTPUT", "fragColor=vec4(d,float(windowStageCount),float(windowExecutedDepth),1.);")
    center, _, _, e = mark()
    axis = (2*(np.arange(64)+.5)-64)/64
    u,v = np.meshgrid(axis,axis[::-1])
    points = plane_points(.3*u,.3*v,center,e)
    with Renderer(64,64,shader) as renderer:
        values = window_values(64,64,Window(11,1))
        values.update(probeCenter=center,probeTransverse=e)
        windowed = renderer.render_float(values)
        values["PK_WindowWidth"] = 0
        single = renderer.render_float(values)
    reference_shader = prefix + formula_source("zero") + probe_main.replace("PROBE_OUTPUT", "fragColor=vec4(d);")
    with Renderer(64,64,reference_shader) as renderer:
        values = values_for(64,64,VIEWS[0],"zero",0.)
        values.update(probeCenter=center,probeTransverse=e)
        reference_raw = renderer.render_float(values)[:,:,0]
        reference = reference_raw.reshape(-1).astype(float)
    cpu = np.minimum(np.abs(signed_field(points,11,0.)),np.abs(signed_field(points,12,0.)))
    gpu = windowed[:,:,0].reshape(-1).astype(float)
    error = np.abs(cpu-gpu)
    single_error = np.abs(single[:,:,0].reshape(-1).astype(float)-reference)
    same_bits = bool(np.array_equal(single[:,:,0].view(np.uint32),reference_raw.view(np.uint32)))
    orbit_trace = trace(points,12)
    assert np.isfinite(gpu).all() and np.isfinite(cpu).all()
    assert error.max() < 1e-4
    assert single_error.max() == 0.
    assert same_bits
    assert (windowed[:,:,1] == 2).all() and (windowed[:,:,2] == 12).all()
    assert orbit_trace["minimum_executed_outer_steps"] == 12
    return {"samples":4096, "cpu_definition":"min(abs(original_signed_field_N11),abs(original_signed_field_N12)); zero offset",
            "window_glsl_vs_numpy_abs_error":quantiles(error),
            "single_window_vs_original_glsl_abs_error":quantiles(single_error),
            "single_window_bitwise_values_equal":same_bits,
            "all_window_gpu_candidate_counts":2,"all_window_gpu_executed_depths":12,
            "cpu_orbit_trace":orbit_trace,"all_finite":True}


def selected(out: Path) -> None:
    width,height = 480,320
    chosen_views = [VIEWS[0],VIEWS[1],VIEWS[4]]
    results: list[WindowRender] = []
    with Renderer(width,height,window_scene()) as renderer:
        renderer_info = renderer.info
        for view in chosen_views:
            value = render_window(renderer,Window(view.depth,1),view=view)
            results.append(value)
            value.image.save(out / f"depth_window_selected_{view.name}.png")
    with Renderer(width,height,window_scene(refined=True)) as renderer:
        refined = render_window(renderer,Window(11,1),refined=True)
        refined.image.save(out / "depth_window_selected_refined.png")

    # Re-render only diagnostics for exact common-pixel comparisons. Existing
    # reference beauty images are reused unchanged; poses match values_for.
    comparisons = []
    with Renderer(width,height,scene_source("fixed")) as renderer:
        for view,value in zip(chosen_views,results):
            values = values_for(width,height,view,"fixed",0.)
            values["uMode"] = 1
            diagnostic = renderer.render_float(values)
            values["uMode"] = 5
            normals = renderer.render_float(values)
            common = positive_hit(diagnostic) & positive_hit(value.diagnostic)
            common &= (normals[:,:,3] == 1) & (value.normals[:,:,3] == 1)
            comparisons.append({"view":view.name,"fixed_coverage":coverage(diagnostic),
                                "fixed_vs_window":compare_depth(diagnostic,value.diagnostic),
                                "fixed_common_foreground_detail":detail_metrics(diagnostic,normals,common),
                                "window_common_foreground_detail":detail_metrics(value.diagnostic,value.normals,common)})
    refinement = compare_depth(results[0].diagnostic,refined.diagnostic)
    probe = field_probe()
    # A deliberately escaped eye tests the distinct empty-window semantics and
    # the legitimate all-background path, including nullable hit-depth extrema.
    with Renderer(32,24,window_scene()) as renderer:
        empty = render_window(renderer,Window(11,1),view=View("empty_window_diagnostic",11,along_x=100.))
    assert empty.record["coverage"]["background"] == 1.
    assert empty.record["stage_counts"]["no_candidate_at_last_evaluation"] == 1.
    assert empty.record["stage_counts"]["min_executed_depth_at_hits"] is None
    assert empty.record["stage_counts"]["max_executed_depth_at_hits"] is None
    assert empty.record["detail_own_foreground"] == []
    report = {"width":width,"height":height,"window_width":1,"terminal_epsilon":0.,
              "renderer":renderer_info,"selected_views":[r.record for r in results],
              "refined_reference":refined.record,"standard_vs_refined":refinement,
              "fixed_vs_window":comparisons,"field_checks":probe,
              "empty_window_diagnostic":empty.record,
              "scene_sha256":hashlib.sha256(window_scene().encode()).hexdigest(),
              "refined_scene_sha256":hashlib.sha256(window_scene(True).encode()).hexdigest(),
              "selection_rule":"Minimal nonzero tested width after the pilot; epsilon remains zero. Coverage intentionally exceeds the baseline; it is not a matched-coverage comparison.",
              "scope":"Three fixed registered views and one tighter march; no animation or performance benchmark; unsigned minimum is not a certified distance bound."}
    (out / "depth_window_selected.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    baseline_data = json.loads((out / "shell_policy_results.json").read_text())
    baseline = next(r for r in baseline_data["views"] if r["view"]=="reference" and r["policy"]=="fixed")
    zero = next(r for r in baseline_data["views"] if r["view"]=="reference" and r["policy"]=="zero")
    panels = [(Image.open(out / "shell_policy_reference_fixed.png"),"Fixed-world δ=0.00262; N=11",baseline["coverage"]["positive_hit"]),
              (Image.open(out / "shell_policy_reference_zero.png"),"Zero offset; N=11",zero["coverage"]["positive_hit"]),
              (results[0].image,"Zero-offset depths 11..12; standard march",results[0].record["coverage"]["positive_hit"]),
              (refined.image,"Zero-offset depths 11..12; tighter march",refined.record["coverage"]["positive_hit"]),
              (results[1].image,"Held out: zero-offset depths 12..13",results[1].record["coverage"]["positive_hit"]),
              (results[2].image,"Held out: transverse camera; depths 11..12",results[2].record["coverage"]["positive_hit"])]
    sheet=Image.new("RGB",(width*2,70+(height+48)*3),(18,24,31))
    draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",18)
    small=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",16)
    draw.text((12,8),"Two adjacent depths fill background without thickening the terminal walls",font=font,fill=(235,240,244))
    draw.text((12,36),"Window width fixed at 1; terminal offset 0; camera and material registered within each comparison.",font=small,fill=(175,191,202))
    for index,(image,title,hit) in enumerate(panels):
        x,y=index%2*width,70+index//2*(height+48)
        sheet.paste(image,(x,y))
        draw.text((x+8,y+height+4),title,font=small,fill=(225,232,238))
        draw.text((x+8,y+height+26),f"Foreground {hit:.3%}",font=small,fill=(225,232,238))
    sheet.save(out / "depth_window_selected_contact_sheet.png")
    print(json.dumps({"field_checks":probe,"standard_vs_refined":refinement}),flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "evidence")
    parser.add_argument("--stage",choices=["pilot","selected","all"],default="all")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage in ["pilot","all"]:
        pilot(args.out)
    if args.stage in ["selected","all"]:
        selected(args.out)


if __name__ == "__main__":
    main()
