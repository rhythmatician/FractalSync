"""Expose exact, source-backed discrete palette selections as sparse steps."""

import hashlib
import json
from pathlib import Path
import sys


def main() -> None:
    score_path, source_path, output_path = map(Path, sys.argv[1:4])
    score_bytes, source_bytes = score_path.read_bytes(), source_path.read_bytes()
    score, source = json.loads(score_bytes), json.loads(source_bytes)
    digest = hashlib.sha256(score_bytes).hexdigest()
    if score['fps'] != 60 or source['fps'] != 60 or source['reference_sha256'] != digest:
        raise ValueError('incompatible score or palette source')
    next_frame = 0
    nodes = []
    for interval in source['intervals']:
        first, end, mode = interval['first_frame'], interval['end_frame_exclusive'], interval['mode']
        if first != next_frame or end <= first or any(score['frames'][i][8] != mode for i in range(first,end)):
            raise ValueError(f'invalid palette interval {first}:{end}')
        if nodes and nodes[-1]['value'] == mode:
            raise ValueError('adjacent equal modes should be merged')
        nodes.append({'frame': first, 'time_seconds': first/60, 'value': mode})
        next_frame = end
    if next_frame != len(score['frames']):
        raise ValueError('palette source does not cover score')
    result = {'version': 1, 'reference_sha256': digest,
              'source_sha256': hashlib.sha256(source_bytes).hexdigest(), 'fps': 60,
              'parameter': 'palette_mode', 'interpolation': 'step',
              'first_frame': 0, 'end_frame_exclusive': next_frame, 'nodes': nodes,
              'limitations': 'Discrete stored mode only; browser verse-transfer colors, palette phase and wavelength, and the offline deep zoom are independent presentation layers. Studio phrase/cue onsets are not live recognition.'}
    output_path.write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    print(json.dumps({'nodes': len(nodes), 'frames': next_frame, 'mismatches': 0}))


if __name__ == '__main__':
    main()
