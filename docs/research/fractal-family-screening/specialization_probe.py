"""Measure fixed-schedule shader specialization without changing any core file.

Only Family, Iterations, BoxRepeats and the verified identity rotation are fixed.
BoxScale and OtherScale remain dynamic, including the selected morph trajectories.
Numbers measure this offscreen renderer and include synchronous pixel readback.
They are not measurements of a target integrated GPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np

from flights import sample_flight
from native import Renderer
from screen import shader_for, uniform_values

HERE = Path(__file__).resolve().parent
TIMES = (0.0, 0.25, 0.5, 0.75, 1.0)


def replace_once(text: str, source: str, replacement: str) -> str:
    if text.count(source) != 1:
        raise ValueError(f'Expected exactly one shader source fragment: {source!r}')
    return text.replace(source, replacement)


def specialized_shader(candidate: str) -> tuple[str, dict[str, int | list[float]]]:
    """Refuse specialization unless every sampled flight state shares constants."""
    reference = sample_flight(candidate, 0.0)['uniforms']
    family = int(reference['Family'])
    iterations = int(reference['Iterations'])
    box_repeats = int(reference['BoxRepeats'])
    if list(reference['Rotation']) != [0, 0, 0]:
        raise ValueError('This experiment supports identity rotation only')
    if candidate not in ('B', 'C'):
        raise ValueError('Only the selected B/C hybrid experiments are supported')
    for t in TIMES:
        state = sample_flight(candidate, t)['uniforms']
        if (state['Family'], state['Iterations'], state['BoxRepeats']) != (family, iterations, box_repeats):
            raise ValueError('Flight changes a proposed specialization constant')
        if list(state['Rotation']) != [0, 0, 0]:
            raise ValueError('Flight changes the proposed identity rotation')
    shader = shader_for('hybrid')
    shader = replace_once(shader, 'uniform int Family, Iterations;',
                          f'const int Family = {family};\nconst int Iterations = {iterations};')
    shader = replace_once(shader, 'uniform int BoxRepeats;',
                          f'const int BoxRepeats = {box_repeats};')
    shader = replace_once(shader, 'mat3 rotation=turn(Rotation);',
                          'mat3 rotation=mat3(1.0);')
    return shader, {'Family': family, 'Iterations': iterations,
                    'BoxRepeats': box_repeats, 'Rotation': [0.0, 0.0, 0.0]}


def compare_state(baseline: Renderer, specialized: Renderer,
                  candidate: str, t: float, width: int, height: int) -> dict:
    values = uniform_values(sample_flight(candidate, t), width, height)
    first = baseline.render(values)
    second = specialized.render(values)
    beauty_delta = first.astype(np.int16) - second.astype(np.int16)
    values['uMode'] = 1
    base_data = baseline.render_float(values)
    spec_data = specialized.render_float(values)
    both_hits = (base_data[:, :, 2] == 1) & (spec_data[:, :, 2] == 1)
    depth_delta = abs(base_data[:, :, 0] - spec_data[:, :, 0])
    hit_depth_delta = depth_delta[both_hits]
    hit_depth_relative = hit_depth_delta / np.maximum(abs(base_data[:, :, 0][both_hits]), 1e-20)
    return {
        't': t,
        'beauty_exact_match': bool(np.array_equal(first, second)),
        'beauty_max_channel_difference_255': int(abs(beauty_delta).max()),
        'beauty_rmse_255': float(np.sqrt(np.mean(beauty_delta.astype(float) ** 2))),
        'beauty_changed_pixel_fraction': float(np.any(beauty_delta != 0, axis=2).mean()),
        'status_mismatch_pixels': int(np.count_nonzero(base_data[:, :, 2] != spec_data[:, :, 2])),
        'ray_step_mismatch_pixels': int(np.count_nonzero(base_data[:, :, 1] != spec_data[:, :, 1])),
        'max_depth_difference': float(depth_delta.max()),
        'max_hit_depth_difference': float(hit_depth_delta.max()) if hit_depth_delta.size else None,
        'max_hit_relative_depth_difference': float(hit_depth_relative.max()) if hit_depth_relative.size else None,
        'diagnostics_exact_match': bool(np.array_equal(base_data, spec_data)),
        'baseline_nonfinite_values': int(np.count_nonzero(~np.isfinite(base_data))),
        'specialized_nonfinite_values': int(np.count_nonzero(~np.isfinite(spec_data))),
    }


def measure(candidate: str, width: int, height: int, repeats: int) -> dict:
    source, constants = specialized_shader(candidate)
    baseline_source = shader_for('hybrid')
    baseline = Renderer(width, height, baseline_source)
    specialized = Renderer(width, height, source)
    try:
        checks = [compare_state(baseline, specialized, candidate, t, width, height) for t in TIMES]
        states = [uniform_values(sample_flight(candidate, t), width, height) for t in TIMES]
        # Warm both programs, framebuffer targets and every tested morphology.
        for _ in range(2):
            for values in states:
                baseline.render(values)
                specialized.render(values)
        records = []
        for repeat in range(repeats):
            for index, values in enumerate(states):
                order = ('baseline', 'specialized') if (repeat + index) % 2 == 0 else ('specialized', 'baseline')
                record = {'repeat': repeat, 't': TIMES[index], 'order': list(order)}
                for name in order:
                    renderer = baseline if name == 'baseline' else specialized
                    start = time.perf_counter_ns()
                    renderer.render(values)
                    record[name + '_seconds'] = (time.perf_counter_ns() - start) * 1e-9
                records.append(record)
        before = [r['baseline_seconds'] for r in records]
        after = [r['specialized_seconds'] for r in records]
        ratios = [r['baseline_seconds'] / r['specialized_seconds'] for r in records]
        per_state = []
        for t in TIMES:
            rows = [r for r in records if r['t'] == t]
            b = statistics.median(r['baseline_seconds'] for r in rows)
            s = statistics.median(r['specialized_seconds'] for r in rows)
            per_state.append({'t': t, 'baseline_median_seconds': b,
                              'specialized_median_seconds': s, 'median_time_ratio': b / s})
        return {
            'candidate': candidate, 'renderer': baseline.info, 'resolution': [width, height],
            'frozen_constants': constants, 'dynamic_scales': ['BoxScale', 'OtherScale'],
            'baseline_shader_sha256': hashlib.sha256(baseline_source.encode()).hexdigest(),
            'specialized_shader_sha256': hashlib.sha256(source.encode()).hexdigest(),
            'verification': checks,
            'timing': {
                'pairs': len(records), 'warmup_passes_per_state_and_program': 2,
                'baseline_median_seconds': statistics.median(before),
                'specialized_median_seconds': statistics.median(after),
                'ratio_of_median_times': statistics.median(before) / statistics.median(after),
                'paired_ratio_median': statistics.median(ratios),
                'paired_ratio_p10': float(np.percentile(ratios, 10)),
                'paired_ratio_p90': float(np.percentile(ratios, 90)),
                'per_state': per_state,
                'records': records,
            },
        }
    finally:
        specialized.close()
        baseline.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--width', type=int, default=480)
    parser.add_argument('--height', type=int, default=270)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--out', type=Path, default=HERE / 'evidence/specialization.json')
    args = parser.parse_args()
    if args.width <= 0 or args.height <= 0 or args.repeats < 2:
        raise ValueError('Positive resolution and at least two timing repeats required')
    result = {'experiment': 'Fixed schedule and identity rotation compile-time specialization',
              'scope': 'Only the selected B/C presets and fixed iteration counts; scale morphs remain dynamic.',
              'limitations': ['llvmpipe software OpenGL, not a target integrated GPU',
                             'Synchronous CPU wall time includes pixel readback',
                             'Other renders may be active; alternating paired order reduces but does not remove contention',
                             'Five tested states establish sample parity, not universal equivalence'],
              'candidates': []}
    for candidate in ('B', 'C'):
        row = measure(candidate, args.width, args.height, args.repeats)
        result['candidates'].append(row)
        timing = row['timing']
        print(json.dumps({'candidate': candidate, 'paired_ratio_median': timing['paired_ratio_median'],
                          'ratio_of_median_times': timing['ratio_of_median_times'],
                          'all_beauty_exact': all(x['beauty_exact_match'] for x in row['verification']),
                          'all_diagnostics_exact': all(x['diagnostics_exact_match'] for x in row['verification'])}), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
