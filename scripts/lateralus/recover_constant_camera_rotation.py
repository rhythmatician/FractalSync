"""Capture source-defined inherited camera rotation holds as sparse nodes."""

import hashlib
import json
from pathlib import Path
import sys


def main() -> None:
    score_path, output_path = map(Path, sys.argv[1:3])
    score_bytes = score_path.read_bytes()
    score = json.loads(score_bytes)
    if score['fps'] != 60 or len(score['frames']) != 33856:
        raise ValueError('unexpected approved score')
    # Each value is inherited from earlier state or calculated alignment;
    # it must be recomputed when upstream rotation/geometry changes.
    windows = [
        (23940, 24057, 'human-held-camera.json: held vocal incoming rotation'),
        (26313, 26999, 'finale-camera-drives.json: inherited finale entrance rotation'),
        (31249, 31620, 'pinch-camera.json: incoming rotation before alignment'),
        (31860, 33856, 'outro-camera-components.json: final vertical alignment'),
    ]
    spans = []
    for first, stop, source in windows:
        value = score['frames'][first][9]
        if any(frame[9] != value for frame in score['frames'][first:stop]):
            raise ValueError(f'rotation differs in {first}:{stop}')
        spans.append({'first_frame': first, 'end_frame_exclusive': stop,
                      'start_seconds': first/60, 'end_seconds': stop/60,
                      'value': value, 'interpolation': 'constant',
                      'nodes': [{'time_seconds': first/60, 'value': value},
                                {'time_seconds': stop/60, 'value': value}],
                      'source_evidence': source,
                      'dependency': 'inherited or computed from earlier rotation; not an independent global angle'})
    result = {'version': 1, 'reference_sha256': hashlib.sha256(score_bytes).hexdigest(),
              'fps': 60, 'parameter': 'camera_rotation', 'space': 'unwrapped_radians',
              'interval': 'half_open', 'spans': spans,
              'limitations': 'Stored rotation holds are source-defined and inherited/computed; editing upstream state must recompute their values. Stateful zoom-gated rotation elsewhere is not represented. Browser/offline render may differ.'}
    output_path.write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    print(json.dumps({'spans': len(spans), 'frames': sum(b-a for a,b,_ in windows), 'max_error': 0.}))


if __name__ == '__main__':
    main()
