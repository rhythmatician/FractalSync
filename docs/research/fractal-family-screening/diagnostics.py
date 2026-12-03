"""Reproduce sampled numerical evidence for the four final camera/morph flights.

This records finite-orbit rendering observations, not geometric clearance proofs.
Wall times include synchronous readback and can include competing CPU workloads;
the supplied evidence was collected while other llvmpipe rendering was active.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

from flights import PRESETS, sample_detail, sample_flight
from native import Renderer, UniformValue
from screen import shader_for, uniform_values

HERE = Path(__file__).resolve().parent
UniformMap = dict[str, UniformValue]
MetricRow = dict[str, float | int | None]


def validate_uniforms(values: Mapping[str, UniformValue]) -> None:
    """Reject unsupported caps and degenerate cameras before making a GL call."""
    for key, value in values.items():
        if not np.all(np.isfinite(np.asarray(value))):
            raise ValueError(f"Nonfinite uniform {key}")
    for key, lower, upper in (
        ('uMaxSteps', 1, 1024), ('Iterations', 1, 96),
        ('PK_MI', 0, 32), ('PK_MnIterations', 0, 32),
        ('PK_ColorIterations', 0, 32), ('Family', 0, 3),
        ('BoxRepeats', 1, 95),
    ):
        if key in values:
            value = float(cast(float, values[key]))
            if value != int(value) or not lower <= value <= upper:
                raise ValueError(f"{key} must be an integer in {lower}..{upper}")
    if 'MinRad2' in values and not 0 < cast(float, values['MinRad2']) <= 1:
        raise ValueError('MinRad2 must be in (0,1]')
    if 'PK_MnScale' in values and cast(float, values['PK_MnScale']) <= 0:
        raise ValueError('PK_MnScale must be positive')
    for key in ('Scale', 'BoxScale', 'OtherScale'):
        if key in values and values[key] == 0:
            raise ValueError(f'{key} cannot be zero in these experiments')
    for key in ('uMinEpsilon', 'uMaxDistance', 'FOV', 'uAOScale'):
        if cast(float, values[key]) <= 0:
            raise ValueError(f'{key} must be positive')
    if not 0 < cast(float, values['uStepScale']) <= 1:
        raise ValueError('uStepScale must be in (0,1]')
    forward = np.asarray(values['Target']) - np.asarray(values['Eye'])
    if np.linalg.norm(forward) == 0:
        raise ValueError('Camera target equals eye')
    if np.linalg.norm(np.cross(forward, np.asarray(values['Up']))) == 0:
        raise ValueError('Camera up is parallel to the view direction')


def state(candidate: str, t: float, width: int, height: int) -> UniformMap:
    values = cast(UniformMap, uniform_values(sample_flight(candidate, t), width, height))
    validate_uniforms(values)
    return values


def primary_metrics(data: NDArray[np.float32], t: float) -> MetricRow:
    status = data[:, :, 2]
    hit = status == 1
    steps = data[:, :, 1]
    distances = data[:, :, 0][hit]
    pixels = int(status.size)
    return {
        't': t,
        'pixel_count': pixels,
        'hit_fraction': float(hit.mean()),
        'escape_fraction': float((status == 2).mean()),
        'unresolved_fraction': float((status == 0).mean()),
        'nonfinite_primary_fraction': float((status < 0).mean()),
        'nonfinite_output_fraction': float((~np.isfinite(data).all(axis=2)).mean()),
        'zero_distance_hit_count': int(np.count_nonzero(hit & (data[:, :, 0] == 0))),
        'nonpositive_final_de_hit_count': int(np.count_nonzero(hit & (data[:, :, 3] <= 0))),
        'hit_distance_median': float(np.median(distances)) if distances.size else None,
        'hit_distance_min': float(distances.min()) if distances.size else None,
        'steps_mean': float(steps.mean()),
        'steps_p95': float(np.percentile(steps, 95)),
        'steps_max': int(steps.max()),
        'primary_de_calls': int(steps.sum(dtype=np.float64)),
    }


def extreme(rows: list[MetricRow], key: str, maximum: bool = True) -> dict[str, float]:
    populated = [(float(row[key]), float(cast(float, row['t'])))
                 for row in rows if row[key] is not None]
    if not populated:
        raise ValueError(f'No finite records for {key}')
    selected = (max if maximum else min)(populated, key=lambda pair: pair[0])
    return {'value': selected[0], 't': selected[1]}


def primary_pass(candidate: str, count: int, width: int, height: int) -> dict[str, object]:
    rows: list[MetricRow] = []
    with Renderer(width, height, shader_for(PRESETS[candidate]['family'])) as renderer:
        info = renderer.info
        for index, t in enumerate(np.linspace(0.0, 1.0, count)):
            values = state(candidate, float(t), width, height)
            values['uMode'] = 1
            rows.append(primary_metrics(renderer.render_float(values), float(t)))
            if index % 30 == 0 or index == count - 1:
                print(f'{candidate}: primary diagnostics {index + 1}/{count}', flush=True)
    return {
        'resolution': [width, height], 'sample_count': count, 'renderer': info,
        'summary': {
            'max_unresolved_fraction': extreme(rows, 'unresolved_fraction'),
            'max_nonfinite_primary_fraction': extreme(rows, 'nonfinite_primary_fraction'),
            'max_nonfinite_output_fraction': extreme(rows, 'nonfinite_output_fraction'),
            'min_median_hit_distance': extreme(rows, 'hit_distance_median', maximum=False),
            'min_hit_distance': extreme(rows, 'hit_distance_min', maximum=False),
            'max_zero_distance_hit_count': extreme(rows, 'zero_distance_hit_count'),
            'mean_steps_across_all_pixels_and_frames': float(np.mean([r['steps_mean'] for r in rows])),
            'max_frame_steps_mean': extreme(rows, 'steps_mean'),
            'max_frame_steps_p95': extreme(rows, 'steps_p95'),
            'primary_de_calls_total': sum(int(cast(int, r['primary_de_calls'])) for r in rows),
        },
        'frames': rows,
    }


def center_pass(candidate: str, count: int) -> dict[str, object]:
    records: list[dict[str, float | None]] = []
    nonfinite_count = nonpositive_count = epsilon_hit_count = 0
    with Renderer(1, 1, shader_for(PRESETS[candidate]['family'])) as renderer:
        for t in np.linspace(0.0, 1.0, count):
            values = state(candidate, float(t), 1, 1)
            values['uMode'] = 3
            de = float(renderer.render_float(values)[0, 0, 0])
            finite = bool(np.isfinite(de))
            nonfinite_count += int(not finite)
            nonpositive_count += int(finite and de <= 0)
            epsilon_hit_count += int(finite and de < cast(float, values['uMinEpsilon']))
            records.append({'t': float(t), 'de': de if finite else None})
    finite_records = [r for r in records if r['de'] is not None]
    minimum = min(finite_records, key=lambda r: cast(float, r['de']))
    maximum = max(finite_records, key=lambda r: cast(float, r['de']))
    return {
        'sample_count': count, 'resolution': [1, 1],
        'minimum': minimum, 'maximum': maximum,
        'nonfinite_count': nonfinite_count, 'nonpositive_count': nonpositive_count,
        'count_below_ray_hit_epsilon': epsilon_hit_count,
        'interpretation': 'Finite-orbit DE at camera center only; not a conservative clearance certificate.',
        'samples': records,
    }


def shading_pass(candidate: str, width: int, height: int) -> dict[str, object]:
    rows: list[dict[str, float | int]] = []
    with Renderer(width, height, shader_for(PRESETS[candidate]['family'])) as renderer:
        for t in np.linspace(0.0, 1.0, 9):
            values = state(candidate, float(t), width, height)
            values['uMode'] = 4
            data = renderer.render_float(values)
            rows.append({
                't': float(t), 'pixel_count': width * height,
                'normal_fallback_count': int(np.count_nonzero(data[:, :, 0] > .5)),
                'nonfinite_shading_count': int(np.count_nonzero(data[:, :, 1] > .5)),
                'nonfinite_output_count': int(np.count_nonzero(~np.isfinite(data).all(axis=2))),
            })
    return {
        'sample_count': 9, 'resolution': [width, height],
        'normal_fallback_total': sum(int(r['normal_fallback_count']) for r in rows),
        'nonfinite_shading_total': sum(int(r['nonfinite_shading_count']) for r in rows),
        'nonfinite_output_total': sum(int(r['nonfinite_output_count']) for r in rows),
        'frames': rows,
    }


def budget_pass(candidate: str) -> dict[str, object]:
    width, height = 480, 270
    rows: list[dict[str, object]] = []
    variants = ('default', 'shadows_off', 'step_cap_256')
    with Renderer(width, height, shader_for(PRESETS[candidate]['family'])) as renderer:
        for index, t in enumerate(np.linspace(0.0, 1.0, 5)):
            # Rotate presentation order; times remain explicitly contention-sensitive.
            order = variants[index % 3:] + variants[:index % 3]
            for variant in order:
                values = state(candidate, float(t), width, height)
                if variant == 'shadows_off':
                    values['uShadows'] = 0
                elif variant == 'step_cap_256':
                    values['uMaxSteps'] = min(256, cast(int, values['uMaxSteps']))
                validate_uniforms(values)
                values['uMode'] = 1
                data = renderer.render_float(values)
                metrics = primary_metrics(data, float(t))
                hits = int(np.count_nonzero(data[:, :, 2] == 1))
                values['uMode'] = 0
                renderer.render(values)  # Warm exactly this resolution/variant/state.
                started = time.perf_counter()
                renderer.render(values)
                seconds = time.perf_counter() - started
                rows.append({
                    't': float(t), 'variant': variant,
                    'uMaxSteps': values['uMaxSteps'], 'uShadows': values['uShadows'],
                    'warm_beauty_seconds_with_readback': seconds,
                    'primary': metrics,
                    'fixed_normal_and_ao_de_calls': 10 * hits,
                    'shadow_de_calls_upper_bound': 32 * hits if values['uShadows'] else 0,
                    'actual_shadow_de_calls': None,
                })
            print(f'{candidate}: budget comparisons {index + 1}/5', flush=True)
    summary = {}
    for variant in variants:
        selected = [r for r in rows if r['variant'] == variant]
        metrics = [cast(MetricRow, r['primary']) for r in selected]
        summary[variant] = {
            'mean_primary_de_calls': float(np.mean([m['primary_de_calls'] for m in metrics])),
            'max_unresolved_fraction': max(float(cast(float, m['unresolved_fraction'])) for m in metrics),
            'warm_beauty_seconds_median': float(np.median([r['warm_beauty_seconds_with_readback'] for r in selected])),
            'warm_beauty_seconds_min': min(cast(float, r['warm_beauty_seconds_with_readback']) for r in selected),
            'warm_beauty_seconds_max': max(cast(float, r['warm_beauty_seconds_with_readback']) for r in selected),
        }
    return {
        'resolution': [width, height], 'state_count': 5,
        'timing_method': 'One untimed beauty warmup, one timed beauty render plus synchronous readback per state/variant. Order rotated across states.',
        'timing_limit': 'Contention-sensitive llvmpipe wall times; other rendering ran concurrently. These are not isolated GPU benchmarks or evidence for target-device FPS.',
        'work_count_method': 'Exact primary DE-call counts from shader mode 1; 4 normal + 6 AO calls per hit. Shadow loop actual calls uninstrumented, at most 32 per hit.',
        'summary': summary, 'samples': rows,
    }


def source_hashes() -> dict[str, str]:
    names = ('diagnostics.py', 'flights.py', 'presets.json', 'screen.py',
             'scene.frag', 'box.glsl', 'hybrid.glsl', 'pseudo.glsl', 'native.py',
             'detail-presets.json', 'detail-target.json')
    return {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in names}


def detail_pass() -> dict[str, object]:
    """Check 1x/4x/16x/64x points on the fixed-morphology physical approach."""
    rows: list[dict[str, object]] = []
    width, height = 480, 270
    with Renderer(width, height, shader_for('box')) as renderer:
        for factor in (1.0, 4.0, 16.0, 64.0):
            progress = np.log(factor) / np.log(64.0)
            lo, hi = 0.0, 1.0
            for _ in range(60):
                mid = .5 * (lo + hi)
                if mid * mid * (3.0 - 2.0 * mid) < progress:
                    lo = mid
                else:
                    hi = mid
            t = .5 * (lo + hi)
            preset = sample_detail(t)
            values = cast(UniformMap, uniform_values(preset, width, height))
            validate_uniforms(values)
            values['uMode'] = 1
            primary = primary_metrics(renderer.render_float(values), t)
            values['uMode'] = 4
            shaded = renderer.render_float(values)
            values['uMode'] = 3
            center = float(renderer.render_float(values)[0, 0, 0])
            rows.append({
                'approach_factor': factor, 't': t, 'primary': primary,
                'camera_center_de': center if np.isfinite(center) else None,
                'normal_fallback_count': int(np.count_nonzero(shaded[:, :, 0] > .5)),
                'nonfinite_shading_count': int(np.count_nonzero(shaded[:, :, 1] > .5)),
            })
    return {
        'resolution': [width, height],
        'interpretation': 'Fixed formula parameters and FOV, physical camera translation toward the selected surface; only four sampled approach states.',
        'samples': rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE / 'evidence' / 'final-screening.json')
    parser.add_argument('--candidates', default='ABCD')
    parser.add_argument('--primary-count', type=int, default=121)
    parser.add_argument('--center-count', type=int, default=401)
    parser.add_argument('--width', type=int, default=320)
    parser.add_argument('--height', type=int, default=180)
    args = parser.parse_args()
    if args.primary_count < 2 or args.center_count < 2 or args.width < 1 or args.height < 1:
        parser.error('Expected at least two time samples and positive image dimensions')
    if not args.candidates or any(c not in PRESETS for c in args.candidates):
        parser.error('Candidates must be a nonempty selection of A/B/C/D')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, object] = {}
    report: dict[str, object] = {
        'schema': 'fractal-family-screening-diagnostics-v1',
        'python': platform.python_version(), 'numpy': np.__version__,
        'source_sha256': source_hashes(),
        'limitations': [
            'Finite iteration counts and finite time/pixel samples only.',
            'Artist distance estimators are not certified SDFs or collision bounds.',
            'Positive camera-center DE does not certify a camera volume or the space between sampled times.',
            'Mode 4 flags nonfinite shading before tone mapping and explicit normal fallbacks, not general visual quality.',
            'Timing includes synchronous readback under concurrent software-rendering load.',
        ],
        'candidates': results,
    }
    for candidate in args.candidates:
        started = time.perf_counter()
        result = {
            'name': PRESETS[candidate]['name'],
            'primary': primary_pass(candidate, args.primary_count, args.width, args.height),
            'camera_center': center_pass(candidate, args.center_count),
            'shading': shading_pass(candidate, args.width, args.height),
            'budget_comparison': budget_pass(candidate),
        }
        result['collection_seconds'] = time.perf_counter() - started
        results[candidate] = result
        if source_hashes() != report['source_sha256']:
            raise RuntimeError('Research source files changed during collection; rerun against a fixed state')
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(f'{candidate}: evidence checkpoint saved ({result["collection_seconds"]:.1f}s)', flush=True)
    report['detail_approach'] = detail_pass()
    if source_hashes() != report['source_sha256']:
        raise RuntimeError('Research source files changed during collection; rerun against a fixed state')
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(str(args.out), flush=True)


if __name__ == '__main__':
    main()
