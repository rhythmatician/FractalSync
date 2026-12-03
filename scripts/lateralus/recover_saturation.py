"""Replay the studio score's saturation automation and historical edits."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def smooth(x: np.ndarray) -> np.ndarray:
    u = np.clip(x, 0, 1)
    return u**3*(10+u*(-15+6*u))


def ease(x: np.ndarray) -> np.ndarray:
    u = np.clip(x, 0, 1)
    return u**4*(35+u*(-84+u*(70-20*u)))


def main() -> None:
    generator_path, approved_path, output_path = map(Path, sys.argv[1:4])
    generator_bytes, approved_bytes = generator_path.read_bytes(), approved_path.read_bytes()
    generator, approved = json.loads(generator_bytes), json.loads(approved_bytes)
    fps = approved['fps']
    if fps != 60 or generator['fps'] != fps or len(generator['frames']) != len(approved['frames']):
        raise ValueError('incompatible scores')
    cues = np.array([0., 73.76666666666667, 98.85, 124.04, 152.66,
                     168.97, 178.68, 203.55, 231.02, 247.93, 271.71,
                     289., 297., 305., 322., 20327/60, 372., 399.,
                     399.78333333333336, 405.3, 439., 499.68, 517.05, 531.])
    t = np.arange(len(approved['frames'])) / fps
    section = np.searchsorted(cues, t, side='right')-1
    values = np.full(len(t), .78)
    values[np.isin(section, [5, 10])] = 1.
    values[(section >= 11) & (section <= 15)] = .83
    for n in range(2, len(cues)):
        active = section == n
        previous = 1. if n-1 in (5, 10) else (.83 if 11 <= n-1 <= 15 else .78)
        duration = .05 if n in (11, 17, 18) else (1.1 if n in (16, 21) else .7)
        mix = smooth((t[active]-cues[n])/duration)
        values[active] = previous + (values[active]-previous)*mix
    expected_generator = np.asarray(generator['frames'])[:, 6]
    generator_error = float(np.max(abs(values-expected_generator)))
    if generator_error > 1e-12:
        raise ValueError(f'generator saturation mismatch: {generator_error}')
    baseline = values.copy()
    i = np.flatnonzero((t >= 166.2) & (t < 170.8))
    clock = (t[i]-ease((t[i]-166.2)/4.6))*fps
    lower = np.floor(clock).astype(int)
    frac = clock-lower
    values[i] = baseline[lower]*(1-frac)+baseline[lower+1]*frac
    j = np.flatnonzero((t >= 396.) & (t < 405.3))
    values[j] = np.where(t[j] < 400.95, .78*(1-ease((t[j]-397.2)/3.75)),
                         .78*ease((t[j]-400.95)/.55))
    reference = np.asarray(approved['frames'])[:, 6]
    error = float(np.max(abs(values-reference)))
    if error > 1e-12:
        worst = int(np.argmax(abs(values-reference)))
        raise ValueError(f'approved saturation mismatch: {error} at {worst}/{fps}')
    output = {'version': 1, 'fps': fps, 'first_frame': 0,
              'end_frame_exclusive': len(t),
              'reference_sha256': hashlib.sha256(approved_bytes).hexdigest(),
              'generator_sha256': hashlib.sha256(generator_bytes).hexdigest(),
              'generator_saturation': baseline.tolist(), 'saturation': values.tolist(),
              'max_generator_error': generator_error, 'max_approved_error': error,
              'source': {'generator_cues': cues.tolist(), 'base': .78,
                         'post_chorus': 1., 'bridge': .83,
                         'crossfade': 'quintic smoothstep',
                         'handoff_warp': {'start': 166.2, 'end_exclusive': 170.8,
                                          'delay_seconds': 1., 'easing': 'septic smoothstep',
                                          'sampling': 'linear frame interpolation', 'history_line': 39272},
                         'human': {'fade_start': 397.2, 'fade_seconds': 3.75,
                                   'restore_start': 400.95, 'restore_seconds': .55,
                                   'easing': 'septic smoothstep'}},
              'limitations': 'Stored score saturation only; rehearsal page and offline deep-zoom rendering may apply additional presentation effects.'}
    output_path.write_text(json.dumps(output, separators=(',', ':'))+'\n', encoding='utf-8')
    print(json.dumps({'frames': len(t), 'generator_error': generator_error, 'approved_error': error}))


if __name__ == '__main__':
    main()
