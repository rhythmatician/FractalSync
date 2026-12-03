"""Verify and publish source-backed constant camera-center intervals."""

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
    spans = [
        (0, 13895, 'opening-camera-components.json; pre2-post2-camera.json; chorus2-solo-camera.json: tracking weight remains zero through initial gate'),
        (14981, 22341, 'chorus2-solo-camera.json: handoff completes; pre2-post2-camera.json; swing-camera-target.json: aim gate remains zero'),
        (24138, 28993, 'human-solo-camera.json: release completes; finale-camera-drives.json: zero authored center'),
        (31249, 33856, 'pinch-camera.json: release completes; outro-camera-components.json: zero authored center'),
    ]
    output_spans = []
    for start, end, source in spans:
        if not all(frame[2] == 0 and frame[3] == 0 for frame in score['frames'][start:end]):
            raise ValueError(f'center differs in {start}:{end}')
        # Distinguish maximal recorded flat intervals from source ownership.
        for adjacent in (start-1, end):
            if 0 <= adjacent < len(score['frames']):
                frame = score['frames'][adjacent]
                if frame[2] == 0 and frame[3] == 0:
                    raise ValueError(f'interval should extend to frame {adjacent}')
        output_spans.append({'first_frame': start, 'end_frame_exclusive': end,
                             'start_seconds': start/60, 'end_seconds': end/60,
                             'value': [0., 0.], 'interpolation': 'constant',
                             'nodes': [{'time_seconds': start/60, 'value': [0., 0.]},
                                       {'time_seconds': end/60, 'value': [0., 0.]}],
                             'source_evidence': source})
    result = {'version': 1, 'reference_sha256': hashlib.sha256(score_bytes).hexdigest(),
              'fps': 60, 'parameter': 'camera_center', 'space': 'julia_plane',
              'interval': 'half_open', 'spans': output_spans,
              'limitations': 'Values and gates are verified for this studio score. Some boundaries are produced by the completion or start of another tracked or interpolated operation; they are not independent cue changes. Re-evaluate those dependencies after edits.'}
    output_path.write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    print(json.dumps({'spans': len(spans), 'frames': sum(end-start for start,end,_ in spans),
                      'max_error': 0.}))


if __name__ == '__main__':
    main()
