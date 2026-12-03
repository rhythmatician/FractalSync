"""Verify Human seed curve and its endpoint estimator without temp files."""

import hashlib
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / 'docs/research/lateralus'


def main() -> None:
    ref_bytes = (DATA/'choreography-snapshot.json').read_bytes()
    ref = json.loads(ref_bytes)
    curve = json.loads((DATA/'human-seed-spline.json').read_bytes())
    assert curve['reference_sha256'] == hashlib.sha256(ref_bytes).hexdigest()
    assert curve['fps'] == ref['fps'] == 60
    endpoint = curve['endpoint_estimator']
    samples = np.asarray(endpoint['seed_samples'])
    times = np.asarray(endpoint['frame_offsets'])/60
    for axis in range(2):
        coefficients = np.polynomial.polynomial.polyfit(times, samples[:, axis], endpoint['fit_degree'])
        assert abs(coefficients[1]-curve['end_velocity'][axis]) < 1e-12
        assert abs(2*coefficients[2]-curve['end_acceleration'][axis]) < 1e-12
    i = np.arange(curve['first_frame'], curve['first_frame']+curve['frame_count'])
    duration = curve['end_seconds']-curve['start_seconds']
    u = (i/60-curve['start_seconds'])/duration
    # Quintic Hermite basis with zero start velocity and acceleration.
    h00 = 1-10*u**3+15*u**4-6*u**5
    h01 = 10*u**3-15*u**4+6*u**5
    h11 = -4*u**3+7*u**4-3*u**5
    h21 = (u**3-2*u**4+u**5)/2
    result = (h00[:, None]*np.asarray(curve['start']) + h01[:, None]*np.asarray(curve['end'])
              + duration*h11[:, None]*np.asarray(curve['end_velocity'])
              + duration**2*h21[:, None]*np.asarray(curve['end_acceleration']))
    expected = np.asarray(ref['frames'])[i, :2]
    error = float(np.max(abs(result-expected)))
    assert error < 1e-12, error
    print(json.dumps({'frames': len(i), 'max_absolute_seed_error': error, 'endpoint_fit': 'verified'}))


if __name__ == '__main__':
    main()
