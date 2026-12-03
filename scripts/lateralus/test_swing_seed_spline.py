"""Verify the source-recovered Swing seed curve against the approved score."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def test_swing_seed_spline_matches_every_frame() -> None:
    score_path = ROOT / 'docs/research/lateralus/choreography-snapshot.json'
    spline = json.loads((ROOT / 'docs/research/lateralus/swing-seed-spline.json').read_text())
    assert hashlib.sha256(score_path.read_bytes()).hexdigest() == spline['reference_sha256']
    score = json.loads(score_path.read_text())
    assert score['fps'] == spline['fps'] == 60
    assert spline['interpolation'] == 'quintic_smoothstep'
    error = 0.0
    for index in range(spline['first_frame'], spline['first_frame'] + spline['frame_count']):
        t = index / score['fps']
        u = (t - spline['start_seconds']) / (spline['end_seconds'] - spline['start_seconds'])
        weight = u**3 * (10 + u * (-15 + 6*u))
        for axis in (0, 1):
            value = spline['start'][axis] + weight*(spline['end'][axis]-spline['start'][axis])
            error = max(error, abs(value - score['frames'][index][axis]))
    assert error < 1e-12, f'maximum seed error: {error}'
