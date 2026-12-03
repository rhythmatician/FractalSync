"""Capture stable intervals of the source-reconstructed saturation score."""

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
        raise ValueError('incompatible score or saturation source')
    # Boundaries follow original transitions; the pre-fade plateau ends at
    # the fade start even when the first fade sample still equals its baseline.
    windows = [
        (0, 10197, .78, 'original default with historical handoff warp'),
        (10241, 10721, 1., 'post-chorus 1 saturation after warped transition'),
        (10763, 16303, .78, 'default after post-chorus 1 transition'),
        (16345, 17340, 1., 'post-chorus 2 saturation before bridge transition'),
        (17343, 22321, .83, 'bridge saturation after transition'),
        (22386, 23832, .78, 'default until Human fade starts'),
        (24090, 33856, .78, 'default after Human fade restoration'),
    ]
    spans = []
    for first, stop, value, provenance in windows:
        if any(score['frames'][i][6] != value or source['saturation'][i] != value
               for i in range(first, stop)):
            raise ValueError(f'saturation differs in {first}:{stop}')
        spans.append({'first_frame': first, 'end_frame_exclusive': stop,
                      'start_seconds': first/60, 'end_seconds': stop/60,
                      'value': value, 'interpolation': 'constant',
                      'nodes': [{'time_seconds': first/60, 'value': value},
                                {'time_seconds': stop/60, 'value': value}],
                      'source_evidence': provenance})
    result = {'version': 1, 'reference_sha256': digest,
              'source_sha256': hashlib.sha256(source_bytes).hexdigest(), 'fps': 60,
              'parameter': 'color_saturation', 'space': 'linear_saturation',
              'interval': 'half_open', 'spans': spans,
              'limitations': 'Stored score saturation only. Page/shader color processing may modify the visible result. Transitions and original clock warp must remain separate when editing these holds.'}
    output_path.write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    print(json.dumps({'spans': len(spans), 'frames': sum(b-a for a,b,_,_ in windows), 'max_error': 0.}))


if __name__ == '__main__':
    main()
