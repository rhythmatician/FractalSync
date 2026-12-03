"""Registered shader views supporting the finite-shell correspondence study.

SPDX-License-Identifier: GPL-3.0-only
Uses the existing source-backed shader and typed headless renderer unchanged.
Not a benchmark, clearance certificate, or a demonstration of perceptual control.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from visible_recursion import BASE, mark, signed_field

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "fractal-family-screening"
sys.path.insert(0, str(SOURCE))
from native import Renderer, UniformValue


def uniforms(width: int, height: int, depth: int, delta: float) -> dict[str, UniformValue]:
    center, _, _, e = mark()
    normal = np.cross(np.array([1., 0., 0.]), e)
    return {
        "uResolution": [float(width), float(height)], "Eye": center + 0.1 * normal,
        "Target": center, "Up": e, "FOV": 0.6,
        "PK_MI": depth, "PK_Size": BASE.size, "PK_CSize": BASE.csize,
        "PK_C": BASE.constant, "PK_DEoffset": delta, "PK_Offset": BASE.offset,
        "PK_MnIterations": BASE.inner_iterations, "PK_ColorIterations": 4,
        "PK_MnScale": BASE.menger_scale, "PK_MnOffset": BASE.menger_offset,
        "uMaxSteps": 768, "uMinEpsilon": 1e-7, "uStepScale": 0.6,
        "uMaxDistance": 3., "uAOScale": 0.04, "uAOIntensity": 2.1,
        "uExposure": 1., "uShadows": 1, "uMaterial": 1,
        "uJitter": [0., 0.], "uMode": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "evidence")
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=320)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    formula = (SOURCE / "pseudo.glsl").read_text()
    shader = (SOURCE / "scene.frag").read_text().replace("/* FORMULA */", formula)
    metadata = []
    images = []
    depths = []
    with Renderer(args.width, args.height, shader) as renderer:
        renderer_info = renderer.info
        for delta in [0., BASE.shell_offset]:
            for depth in [11, 12]:
                values = uniforms(args.width, args.height, depth, delta)
                pixels = renderer.render(values)
                values["uMode"] = 1
                diagnostic = renderer.render_float(values)
                status = diagnostic[:, :, 2]
                hit = (status == 1) & (diagnostic[:, :, 0] > 0)
                images.append(Image.fromarray(pixels))
                depths.append(diagnostic)
                metadata.append({"depth": depth, "delta": delta,
                                 "positive_distance_hit_fraction": float(hit.mean()),
                                 "far_limit_background_fraction": float((status == 2).mean()),
                                 "unresolved_fraction": float((status == 0).mean()),
                                 "nonfinite_fraction": float((status < 0).mean()),
                                 "median_hit_depth": float(np.median(diagnostic[:, :, 0][hit]))})
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    sheet = Image.new("RGB", (2 * args.width, 2 * (args.height + 36) + 64), (18, 24, 31))
    draw = ImageDraw.Draw(sheet)
    draw.text((14, 8), "D marked neighborhood: same camera, lighting and material", fill=(235, 240, 244), font=font)
    draw.text((14, 34), "N changes geometry; the return chart alone does not fix the finite shell", fill=(175, 191, 202), font=font)
    for index, (image, record) in enumerate(zip(images, metadata)):
        x = (index % 2) * args.width
        y = 64 + (index // 2) * (args.height + 36)
        sheet.paste(image, (x, y))
        draw.text((x + 10, y + args.height + 8), f"N={record['depth']}; δ={record['delta']:g}; hit={record['positive_distance_hit_fraction']:.1%}",
                  fill=(225, 232, 238), font=font)
    sheet.save(args.out / "marked_neighborhood.png")
    depth_comparisons = []
    for index in [0, 2]:
        a, b = depths[index], depths[index + 1]
        both = (a[:, :, 2] == 1) & (b[:, :, 2] == 1) & (a[:, :, 0] > 0) & (b[:, :, 0] > 0)
        relative = np.abs(b[:, :, 0][both] - a[:, :, 0][both]) / a[:, :, 0][both]
        depth_comparisons.append({"delta": [0., BASE.shell_offset][index // 2],
                                  "common_hit_fraction": float(both.mean()),
                                  "relative_depth_change_median": float(np.median(relative)),
                                  "fraction_common_hits_depth_change_over_1pct": float((relative > .01).mean())})

    # Compare the independent float64 transcription to the unchanged source shader
    # at 4096 registered points, separate from the much tighter algebra identity test.
    probe_shader = "#version 330 core\nout vec4 fragColor;\nvec4 orbitTrap;\n" + formula + """
uniform vec3 probeCenter, probeTransverse;
void main() {
    vec2 uv = (2.0 * gl_FragCoord.xy - vec2(64.0)) / 64.0;
    vec3 p = probeCenter + .3 * (vec3(uv.x,0.0,0.0) + uv.y * probeTransverse);
    fragColor = vec4(DE(p));
}
"""
    center, _, _, e = mark()
    axis = (2 * (np.arange(64) + .5) - 64) / 64
    u, v = np.meshgrid(axis, axis[::-1])
    points = center + .3 * (u.reshape(-1, 1) * np.array([1., 0., 0.]) + v.reshape(-1, 1) * e)
    with Renderer(64, 64, probe_shader) as renderer:
        values = uniforms(64, 64, 11, BASE.shell_offset)
        values.update(probeCenter=center, probeTransverse=e)
        gpu = renderer.render_float(values)[:, :, 0].reshape(-1).astype(float)
    cpu = np.abs(signed_field(points, 11, BASE.shell_offset))
    errors = np.abs(gpu - cpu)
    probe = {"samples": 4096, "comparison": "original GLSL float32 unsigned DE vs independent NumPy float64",
             "median_absolute_error": float(np.median(errors)),
             "p95_absolute_error": float(np.quantile(errors, .95)),
             "max_absolute_error": float(errors.max()),
             "all_finite": bool(np.isfinite(gpu).all() and np.isfinite(cpu).all())}
    assert probe["all_finite"]
    assert errors.max() < 1e-4, probe
    result = {"renderer": renderer_info, "width": args.width, "height": args.height,
              "shader_sha256": hashlib.sha256(shader.encode()).hexdigest(),
              "views": metadata, "fixed_camera_depth_comparisons": depth_comparisons,
              "cpu_source_shader_check": probe,
              "scope": "Registered finite-formula renders; floating DE is not physical clearance; no target-GPU timing."}
    (args.out / "rendered_recursion.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
