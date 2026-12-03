"""Capture and verify the held-vocal seed's original Hermite curve."""

import hashlib
import json
from pathlib import Path
import sys


def hermite(u: float, p0: float, p1: float, v1: float, a1: float, duration: float) -> float:
    h00 = 1-10*u**3+15*u**4-6*u**5
    h01 = 10*u**3-15*u**4+6*u**5
    h11 = -4*u**3+7*u**4-3*u**5
    h21 = (u**3-2*u**4+u**5)/2
    return p0*h00+p1*h01+duration*v1*h11+duration*duration*a1*h21


def main() -> None:
    camera_path, reference_path, output_path = map(Path, sys.argv[1:4])
    camera_bytes, ref_bytes = camera_path.read_bytes(), reference_path.read_bytes()
    camera, ref = json.loads(camera_bytes), json.loads(ref_bytes)
    digest = hashlib.sha256(ref_bytes).hexdigest()
    if camera['reference_sha256'] != digest or camera['fps'] != ref['fps'] or ref['fps'] != 60:
        raise ValueError('wrong reference or frame rate')
    c = camera['seed_curve']
    start, end = c['hold_until'], c['end']
    first, stop = round(start*60), round(end*60)
    error = 0.
    for i in range(first, stop):
        u = (i/60-start)/(end-start)
        for axis in range(2):
            val = hermite(u, c['start_position'][axis], c['end_position'][axis],
                          c['end_velocity'][axis], c['end_acceleration'][axis], end-start)
            error = max(error, abs(val-ref['frames'][i][axis]))
    if error > 1e-12:
        raise ValueError(f'approved seed mismatch: {error}')
    output = {'version': 1, 'reference_sha256': digest,
              'source_sha256': camera['source_sha256'],
              'source_evidence_sha256': hashlib.sha256(camera_bytes).hexdigest(),
              'fps': 60, 'first_frame': first, 'frame_count': stop-first,
              'start_seconds': start, 'end_seconds': end, 'interval': 'half_open',
              'parameter': 'seed', 'space': 'complex_parameter_plane',
              'interpolation': 'quintic_hermite', 'start': c['start_position'],
              'end': c['end_position'], 'start_velocity': [0., 0.],
              'start_acceleration': [0., 0.], 'end_velocity': c['end_velocity'],
              'end_acceleration': c['end_acceleration'],
              'endpoint_estimator': {'fit_degree': c['end_fit_degree'],
                                     'frame_offsets': c['end_fit_frame_offsets'],
                                     'seed_samples': c['end_fit_seed_samples'],
                                     'time_coordinate': '(frame - round(end*fps))/fps seconds',
                                     'derivatives': 'velocity = coefficient 1; acceleration = 2*coefficient 2'},
              'verification': {'max_absolute_seed_error': error},
              'limitations': 'Seed only; camera center follows the repelling fixed point and must be recomputed for changed c. This is studio choreography, not a live tracker.'}
    output_path.write_text(json.dumps(output, indent=2)+'\n', encoding='utf8')
    print(json.dumps({'frames': stop-first, 'max_absolute_seed_error': error}))


if __name__ == '__main__':
    main()
