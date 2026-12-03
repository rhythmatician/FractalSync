"""Independent scalar replay of the recovered score saturation."""

from bisect import bisect_right
import hashlib
import json
import math
from pathlib import Path


DATA = Path(__file__).resolve().parents[2] / 'docs/research/lateralus'


def quintic(x: float) -> float:
    u = min(1., max(0., x))
    return u*u*u*(10 + u*(-15 + 6*u))


def septic(x: float) -> float:
    u = min(1., max(0., x))
    return u**4*(35 + u*(-84 + u*(70 - 20*u)))


def value_for(section: int) -> float:
    if section in (5, 10):
        return 1.
    if 11 <= section <= 15:
        return .83
    return .78


def main() -> None:
    score_bytes = (DATA / 'choreography-snapshot.json').read_bytes()
    score = json.loads(score_bytes)
    asset = json.loads((DATA / 'saturation-components.json').read_bytes())
    assert asset['reference_sha256'] == hashlib.sha256(score_bytes).hexdigest()
    assert score['fps'] == asset['fps'] == 60
    cues = [0., 73.76666666666667, 98.85, 124.04, 152.66,
            168.97, 178.68, 203.55, 231.02, 247.93, 271.71,
            289., 297., 305., 322., 20327/60, 372., 399.,
            399.78333333333336, 405.3, 439., 499.68, 517.05, 531.]
    assert asset['source']['generator_cues'] == cues

    def generator(t: float) -> float:
        section = bisect_right(cues, t)-1
        current = value_for(section)
        if section < 2:
            return current
        duration = .05 if section in (11, 17, 18) else (1.1 if section in (16, 21) else .7)
        prior = value_for(section-1)
        return prior+(current-prior)*quintic((t-cues[section])/duration)

    maximum_generator_error = 0.
    maximum_approved_error = 0.
    for i, frame in enumerate(score['frames']):
        t = i / 60
        baseline = generator(t)
        maximum_generator_error = max(maximum_generator_error, abs(baseline-asset['generator_saturation'][i]))
        value = baseline
        if 166.2 <= t < 170.8:
            clock = (t-septic((t-166.2)/4.6))*60
            lower = math.floor(clock)
            frac = clock-lower
            value = generator(lower/60)*(1-frac)+generator((lower+1)/60)*frac
        if 396. <= t < 405.3:
            value = (.78*(1-septic((t-397.2)/3.75)) if t < 400.95
                     else .78*septic((t-400.95)/.55))
        maximum_approved_error = max(maximum_approved_error, abs(value-frame[6]), abs(value-asset['saturation'][i]))
    assert maximum_generator_error < 1e-12, maximum_generator_error
    assert maximum_approved_error < 1e-12, maximum_approved_error
    print(json.dumps({'frames': len(score['frames']), 'generator_error': maximum_generator_error,
                      'approved_error': maximum_approved_error}))


if __name__ == '__main__':
    main()
