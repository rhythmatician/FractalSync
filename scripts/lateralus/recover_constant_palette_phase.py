"""Capture source-verified palette phase holds without scene-based splits."""

import hashlib
import json
from pathlib import Path
import sys


def main() -> None:
    score_path, source_dir, output_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    score_bytes = score_path.read_bytes()
    score = json.loads(score_bytes)
    digest = hashlib.sha256(score_bytes).hexdigest()
    if score['fps'] != 60 or len(score['frames']) != 33856:
        raise ValueError('unexpected approved score')
    definitions = [
        (17373, 22230, 'bridge-phase-components.json', 'phase', 'first_frame',
         'frozen to the recorded value at 300 seconds; future-dependent before 300'),
        (23940, 24057, 'human-palette-score.json', 'phase', 'phase_first_frame',
         'integrated slowdown reaches its held phase; fill handoff remains separate'),
        (26340, 26400, 'solo2-phase-components.json', 'phase', 'first_frame',
         'held solo endpoint; value depends on planned later phase and rate'),
    ]
    spans = []
    for first, end, file, field, first_key, note in definitions:
        blob = (source_dir/file).read_bytes()
        source = json.loads(blob)
        if source['reference_sha256'] != digest or source['fps'] != 60:
            raise ValueError(f'{file}: incompatible source')
        source_first = source[first_key]
        value = score['frames'][first][5]
        if any(score['frames'][i][5] != value or source[field][i-source_first] != value
               for i in range(first, end)):
            raise ValueError(f'{file}: phase differs in {first}:{end}')
        spans.append({'first_frame': first, 'end_frame_exclusive': end,
                      'start_seconds': first/60, 'end_seconds': end/60,
                      'value': value, 'interpolation': 'constant',
                      'nodes': [{'time_seconds': first/60, 'value': value},
                                {'time_seconds': end/60, 'value': value}],
                      'source_file': file, 'source_sha256': hashlib.sha256(blob).hexdigest(),
                      'dependency': note})
    result = {'version': 1, 'reference_sha256': digest, 'fps': 60,
              'parameter': 'palette_phase', 'space': 'unwrapped_cycles',
              'interval': 'half_open', 'spans': spans,
              'limitations': 'Stored score phase only; visible page overlays and offline deep zoom are separate. Holds inherit phase from prior/future-aware studio operations; editable offsets must compose with those dependencies.'}
    output_path.write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    print(json.dumps({'spans': len(spans), 'frames': sum(b-a for a,b,*_ in definitions), 'max_error': 0.}))


if __name__ == '__main__':
    main()
