"""Capture the authored Swing seed spline from the original pre-edit score."""

import hashlib
import json
from pathlib import Path
import sys


def smooth(u: float) -> float:
    return u*u*u*(10+u*(-15+6*u))


def main() -> None:
    source_path, reference_path, output_path = map(Path, sys.argv[1:4])
    source_bytes, reference_bytes = source_path.read_bytes(), reference_path.read_bytes()
    source, reference = json.loads(source_bytes), json.loads(reference_bytes)
    fps = reference['fps']
    if source['fps'] != fps or fps != 60:
        raise ValueError('incompatible score frame rate')
    first, end = 371*fps, 377*fps
    start, finish = source['frames'][first][:2], source['frames'][end][:2]
    maximum = 0.
    for frame in range(first, end):
        weight = smooth((frame/fps-371.)/6.)
        actual = reference['frames'][frame][:2]
        for axis in range(2):
            value = start[axis]+(finish[axis]-start[axis])*weight
            maximum = max(maximum, abs(value-actual[axis]))
    if maximum > 1e-12:
        raise ValueError(f'approved seed differs: {maximum}')
    out = {'version': 1, 'reference_sha256': hashlib.sha256(reference_bytes).hexdigest(),
           'source_sha256': hashlib.sha256(source_bytes).hexdigest(),
           'source_file': source_path.name, 'parameter': 'seed', 'space': 'complex_parameter_plane',
           'interpolation': 'quintic_smoothstep', 'start_seconds': 371., 'end_seconds': 377.,
           'interval': 'half_open', 'fps': fps, 'first_frame': first, 'frame_count': end-first,
           'start': start, 'end': finish, 'start_velocity': [0., 0.], 'end_velocity': [0., 0.],
           'start_acceleration': [0., 0.], 'end_acceleration': [0., 0.],
           'verification': {'max_absolute_seed_error': maximum},
           'provenance': 'Historical transition-stretch edit: endpoints sampled from the pre-edit score; trajectory is authored quintic smoothstep, not a fit to output frames.',
           'limitations': 'Only seed trajectory is represented. Camera tracking, audio-reactive effects outside this interval, and the offline deep-zoom insert remain separate.'}
    output_path.write_text(json.dumps(out, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'frames': end-first, 'max_absolute_seed_error': maximum, 'start': start, 'end': finish}))


if __name__ == '__main__':
    main()
