"""Reproduce the targeted finite-iteration comparisons for candidates A and D.

The tests compare actual camera states and primary-hit depths. They do not
assume that changing an iteration cap merely refines an unchanged surface.
Camera-center values are the shader's heuristic DE, not certified clearance.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from diagnostics import primary_metrics, validate_uniforms
from flights import sample_detail, sample_flight
from native import Renderer, UniformValue
from screen import contact_sheet, shader_for, uniform_values

HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT = 480, 270
UniformMap = dict[str, UniformValue]


def detail_time(factor: float) -> float:
    """Invert sample_detail's monotone smoothstep for a specified approach."""
    if not 1.0 <= factor <= 64.0:
        raise ValueError('Approach factor must be in 1..64')
    if factor == 1.0:
        return 0.0
    if factor == 64.0:
        return 1.0
    progress = math.log(factor) / math.log(64.0)
    lower, upper = 0.0, 1.0
    for _ in range(60):
        midpoint = (lower + upper) / 2.0
        if midpoint * midpoint * (3.0 - 2.0 * midpoint) < progress:
            lower = midpoint
        else:
            upper = midpoint
    return (lower + upper) / 2.0


def compare_depths(
    baseline: NDArray[np.float32], variant: NDArray[np.float32], fov: float,
) -> dict[str, float | int | None]:
    base_hit = baseline[:, :, 2] == 1
    variant_hit = variant[:, :, 2] == 1
    common = base_hit & variant_hit
    count = int(np.count_nonzero(common))
    result: dict[str, float | int | None] = {
        'common_hit_pixel_count': count,
        'common_hit_fraction': float(common.mean()),
        'hit_status_changed_fraction': float((base_hit != variant_hit).mean()),
    }
    names = (
        'median_absolute_depth_change', 'p95_relative_depth_change',
        'p99_relative_depth_change', 'fraction_common_hits_depth_change_over_1pct',
        'fraction_common_hits_depth_change_over_pixel_footprint',
    )
    if not count:
        result.update({name: None for name in names})
        return result
    baseline_depth = baseline[:, :, 0][common].astype(np.float64)
    delta = np.abs(variant[:, :, 0][common].astype(np.float64) - baseline_depth)
    relative = delta / np.maximum(baseline_depth, 1e-8)
    footprint = 2.0 * baseline_depth * fov / HEIGHT
    result.update({
        'median_absolute_depth_change': float(np.median(delta)),
        'p95_relative_depth_change': float(np.percentile(relative, 95)),
        'p99_relative_depth_change': float(np.percentile(relative, 99)),
        'fraction_common_hits_depth_change_over_1pct': float((relative > .01).mean()),
        'fraction_common_hits_depth_change_over_pixel_footprint': float((delta > footprint).mean()),
    })
    return result


def render_state(
    renderer: Renderer, probe: Renderer, preset: dict, changes: dict[str, int],
    label: str, image_dir: Path | None,
) -> tuple[dict[str, object], NDArray[np.float32], Path | None]:
    state = copy.deepcopy(preset)
    state['uniforms'].update(changes)
    values = cast(UniformMap, uniform_values(state, WIDTH, HEIGHT))
    validate_uniforms(values)
    values['uMode'] = 1
    data = renderer.render_float(values)
    camera_values = cast(UniformMap, uniform_values(state, 1, 1))
    camera_values['uMode'] = 3
    center_de = float(probe.render_float(camera_values)[0, 0, 0])
    if not np.isfinite(center_de):
        raise ValueError(f'Nonfinite camera estimator in {label}')
    image_path = None
    if image_dir is not None:
        image_path = image_dir / (label + '.png')
        values['uMode'] = 0
        Image.fromarray(renderer.render(values)).save(image_path)
    report: dict[str, object] = {
        'label': label,
        't': state['t'],
        'iteration_changes': changes,
        'camera_center_de_float32': center_de,
        'camera_eye': values['Eye'],
        'camera_target': values['Target'],
        'camera_target_distance': float(np.linalg.norm(
            np.asarray(values['Target']) - np.asarray(values['Eye']))),
        'FOV': values['FOV'],
        'uMinEpsilon': values['uMinEpsilon'],
        'uStepScale': values['uStepScale'],
        'uMaxSteps': values['uMaxSteps'],
        'primary': primary_metrics(data, float(state['t'])),
    }
    return report, data, image_path


def source_hashes() -> dict[str, str]:
    names = (
        'parameter_tests.py', 'diagnostics.py', 'flights.py', 'presets.json',
        'screen.py', 'scene.frag', 'box.glsl', 'pseudo.glsl', 'native.py',
        'detail-presets.json', 'detail-target.json',
    )
    return {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in names}


def run(image_dir: Path | None) -> dict[str, object]:
    hashes_before = source_hashes()
    rows: list[dict[str, object]] = []
    renderers: dict[str, object] = {}
    if image_dir is not None:
        image_dir.mkdir(parents=True, exist_ok=True)

    cases = {
        'A': [(sample_detail(detail_time(f)), f'{f:g}x') for f in (1.0, 4.0, 16.0, 64.0)],
        'D': [(sample_flight('D', t), f't{t:.2f}') for t in (.33, .66)],
    }
    for candidate, states in cases.items():
        family = 'box' if candidate == 'A' else 'pseudo'
        shader = shader_for(family)
        paths: list[Path] = []
        labels: list[str] = []
        variants = [('base', {'Iterations': 18}), ('iterations22', {'Iterations': 22})]
        if candidate == 'D':
            variants = [
                ('base', {'PK_MI': 11, 'PK_MnIterations': 5}),
                ('outer15', {'PK_MI': 15, 'PK_MnIterations': 5}),
                ('menger7', {'PK_MI': 11, 'PK_MnIterations': 7}),
            ]
        with Renderer(WIDTH, HEIGHT, shader) as renderer, Renderer(1, 1, shader) as probe:
            renderers[candidate] = renderer.info
            for preset, state_label in states:
                base_data = None
                base_camera = 0.0
                for variant, changes in variants:
                    label = f'{candidate}_{state_label}_{variant}'
                    report, data, path = render_state(renderer, probe, preset, changes, label, image_dir)
                    report['candidate'] = candidate
                    report['variant'] = variant
                    if candidate == 'A':
                        report['approach_factor'] = preset['approach_factor']
                    if base_data is None:
                        base_data = data
                        base_camera = cast(float, report['camera_center_de_float32'])
                    else:
                        report['comparison_to_base'] = compare_depths(
                            base_data, data, cast(float, report['FOV']))
                        report['camera_de_change_from_base'] = cast(float, report['camera_center_de_float32']) - base_camera
                    rows.append(report)
                    if path is not None:
                        paths.append(path)
                        labels.append(label.replace('_', ' '))
                print(f'{candidate}: iteration comparison {state_label}', flush=True)
        if image_dir is not None:
            contact_sheet(paths, labels, image_dir / f'{candidate}-iteration-comparison.png', columns=len(variants))

    hashes_after = source_hashes()
    if hashes_before != hashes_after:
        raise RuntimeError('Source files changed during the experiment; rerun before publishing evidence')
    return {
        'experiment': 'Finite-iteration sensitivity of exact final A detail and D flight states',
        'resolution': [WIDTH, HEIGHT],
        'source_sha256': hashes_after,
        'renderer': renderers,
        'method': {
            'A': 'sample_detail at inverse smoothstep times for approach factors 1,4,16,64; fixed cameras; Iterations 18 versus 22',
            'D': 'sample_flight(D,t), t=.33,.66; base outer11/Menger5 versus outer15/Menger5 and outer11/Menger7 separately',
            'camera_de': 'Shader mode3 at the exact camera center, rendered to a 1x1 float target',
            'depth_difference': 'Absolute difference in primary-hit ray depth; relative denominator max(base_depth,1e-8); statistics conditioned on both variants hitting',
            'pixel_footprint': '2 * baseline ray depth * FOV / image height; a transverse world-space comparison scale, not certified geometric error',
        },
        'limits': 'Finite sampled images and heuristic DE values, not proof of infinite detail, geometric clearance, or convergence to an infinite-iteration boundary. No wall-time benchmark is reported.',
        'samples': rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE / 'evidence' / 'iteration-tests.json')
    parser.add_argument('--images', type=Path, help='Optional image directory; use out/ to keep generated previews ignored')
    args = parser.parse_args()
    evidence = run(args.images)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(evidence, indent=2, allow_nan=False) + '\n')
    print(args.out)


if __name__ == '__main__':
    main()
