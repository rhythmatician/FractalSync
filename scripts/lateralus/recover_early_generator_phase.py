"""Replay the original generator's early palette phase from studio bands."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def smooth(x: np.ndarray) -> np.ndarray:
    u = np.clip(x, 0, 1)
    return u**3 * (10 + u * (-15 + 6*u))


def ease(x: np.ndarray) -> np.ndarray:
    u = np.clip(x, 0, 1)
    return u**4 * (35 + u * (-84 + u * (70 - 20*u)))


def main() -> None:
    bands_path, generator_path, output_path = map(Path, sys.argv[1:4])
    band_bytes, generator_bytes = bands_path.read_bytes(), generator_path.read_bytes()
    bands = np.loadtxt(bands_path)
    generator = json.loads(generator_bytes)
    if generator['fps'] != 60 or len(bands) != len(generator['frames']):
        raise ValueError('incompatible studio inputs')
    end = 289 * 60
    t = np.arange(end) / 60
    history = np.empty(len(bands))
    mid = 0.0
    for i, value in enumerate(bands[:, 1]):
        mid += (value - mid) * .018
        history[i] = mid
    crash = next(i for i in range(73*60, 75*60)
                 if bands[i, 2] > .38 and bands[i, 0] > .48
                 and bands[i, 2] - bands[i-3, 2] > .12)
    cues = np.array([0., crash/60, 98.85, 124.04, 152.66, 168.97,
                     178.68, 203.55, 231.02, 247.93, 271.71, 289.])
    def view(section: np.ndarray, at: np.ndarray, raw_mid: np.ndarray) -> np.ndarray:
        index = np.floor(at*60 + .5).astype(int)
        muted = history[index]
        age = np.maximum(at - cues[section], 0)
        result = .58 + .15*muted
        result = np.where(section == 0, .54 + .09*muted, result)
        result = np.where(np.isin(section, [1, 4, 8]), .02 + .13*raw_mid, result)
        result = np.where(section == 3, result + .27*ease((at-137.)/(152.66-137.)), result)
        result = np.where(section == 7, result + .27*ease((at-217.)/(231.02-217.)), result)
        result = np.where(np.isin(section, [5, 10]), np.fmod(.05+.18*age+.30*muted, 1.), result)
        return np.where(section == 9, .67+.15*muted, result)
    sec = np.searchsorted(cues, t, side='right')-1
    raw = bands[:end, 1]
    value = view(sec, t, raw)
    for n in range(2, 11):
        active = sec == n
        previous_t = np.full(active.sum(), cues[n]-1e-7)
        previous = view(np.full(active.sum(), n-1), previous_t, raw[active])
        mix = smooth((t[active]-cues[n])/.7)
        value[active] = previous + (value[active]-previous)*mix
    swell_start = crash/60-.62
    swell_frame = int(np.floor(swell_start*60+.5))
    progress = np.cumsum(.05 + bands[swell_frame:crash, 1]**2)
    active = np.arange(swell_frame, crash)
    mix = smooth(progress/progress[-1])
    value[active] += (.02+.13*raw[active]-value[active])*mix
    reference = np.asarray(generator['frames'])[:end, 5]
    difference = abs(value-reference)
    error = float(np.max(difference))
    if error > 1e-12:
        worst = int(np.argmax(difference))
        raise ValueError(f'generator mismatch {error} at {worst}/60')
    result = {'version': 1, 'fps': 60, 'first_frame': 0, 'end_frame_exclusive': end,
              'bands_sha256': hashlib.sha256(band_bytes).hexdigest(),
              'generator_sha256': hashlib.sha256(generator_bytes).hexdigest(),
              'generator_phase': value.tolist(), 'max_phase_error': error,
              'crash_frame': crash, 'limitations': 'Studio feature replay, not a live microphone or a phase-only authored curve. The intro swell normalizes using the end of the detected swell and is noncausal until the crash.'}
    output_path.write_text(json.dumps(result, separators=(',', ':'))+'\n', encoding='utf-8')
    print(json.dumps({'frames': end, 'crash_frame': crash, 'max_phase_error': error}))


if __name__ == '__main__':
    main()
