"""Recover discrete stored palette selections from generator and cue history."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def ease(x: np.ndarray) -> np.ndarray:
    u = np.clip(x, 0, 1)
    return u**4*(35+u*(-84+u*(70-20*u)))


def intervals(values: np.ndarray) -> list[dict[str, int]]:
    changes = np.r_[0, np.flatnonzero(values[1:] != values[:-1])+1, len(values)]
    return [{'first_frame': int(a), 'end_frame_exclusive': int(b), 'mode': int(values[a])}
            for a, b in zip(changes[:-1], changes[1:])]


def main() -> None:
    phrase_path, onset_path, generator_path, score_path, output_path = map(Path, sys.argv[1:6])
    phrase_bytes, onset_bytes, generator_bytes, score_bytes = (
        p.read_bytes() for p in (phrase_path, onset_path, generator_path, score_path))
    phrases, overrides, generator, score = map(json.loads,
        (phrase_bytes, onset_bytes, generator_bytes, score_bytes))
    fps = score['fps']
    if fps != 60 or generator['fps'] != fps or len(generator['frames']) != len(score['frames']):
        raise ValueError('incompatible evidence')
    onset_by_section = {}
    for row in phrases:
        if row['track'] != 'studio' or row['syllables'] != 8 or row['section'] not in ('verse_1', 'verse_2'):
            continue
        onset = row['start_seconds']
        onset = next((corrected for original, corrected in overrides if abs(original-onset) < .001), onset)
        onset_by_section[row['section']] = min(onset, onset_by_section.get(row['section'], onset))
    if set(onset_by_section) != {'verse_1', 'verse_2'}:
        raise ValueError('missing verse-8 phrase evidence')
    t = np.arange(len(score['frames']))/fps
    mode = np.zeros(len(t), dtype=int)
    for start, white, stop, label in [(98.85, 100.15, 124.04, 'verse_1'),
                                       (178.68, 179.84, 203.55, 'verse_2')]:
        m = (t >= start) & (t < stop)
        mode[m] = np.where(t[m] < white, 1, np.where(t[m] < onset_by_section[label], 2, 3))
    mode[((t >= 168.97) & (t < 178.68)) | ((t >= 271.71) & (t < 289.))] = 4
    generator_mode = np.asarray(generator['frames'])[:, 8]
    if not np.array_equal(mode, generator_mode):
        bad = np.flatnonzero(mode != generator_mode)
        raise ValueError(f'generator mode mismatch: {bad[:10].tolist()}')
    original = mode.copy()
    i = np.flatnonzero((t >= 166.2) & (t < 170.8))
    lower = np.floor((t[i]-ease((t[i]-166.2)/4.6))*fps).astype(int)
    mode[i] = original[lower]  # Historical edit preserves discrete integer mode.
    actual = np.asarray(score['frames'])[:, 8]
    if not np.array_equal(mode, actual):
        bad = np.flatnonzero(mode != actual)
        raise ValueError(f'approved mode mismatch: {bad[:10].tolist()}')
    out = {'version': 1, 'fps': fps, 'first_frame': 0, 'end_frame_exclusive': len(t),
           'reference_sha256': hashlib.sha256(score_bytes).hexdigest(),
           'generator_sha256': hashlib.sha256(generator_bytes).hexdigest(),
           'phrases_sha256': hashlib.sha256(phrase_bytes).hexdigest(),
           'onset_overrides_sha256': hashlib.sha256(onset_bytes).hexdigest(),
           'verse_8_corrected_onsets': onset_by_section,
           'intervals': intervals(mode), 'generator_intervals': intervals(original),
           'source': 'Generator palette assignment and phrase onsets, plus historical command 39272 discrete floor-sampled handoff warp.',
           'limitations': 'Stored palette mode only. Continuous-time page/shader palette transitions and offline deep zoom are separate. Studio cue/onset evidence does not establish live tracking.'}
    output_path.write_text(json.dumps(out, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'frames': len(t), 'generator_mismatches': 0, 'approved_mismatches': 0,
                      'corrected_onsets': onset_by_section}))


if __name__ == '__main__':
    main()
