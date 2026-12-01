"""Capture source-backed zero-Drive camera zoom holds as sparse nodes."""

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
    # These windows are explicitly held by the original camera operations.
    # The start/end may coincide with a coincidentally equal transition frame;
    # retain operation boundaries so later edits do not hide dependencies.
    windows = [
        (1800, 4389, .82, 'opening-camera-components.json: intro settled before swell'),
        (5931, 9046, 1.35, 'opening-camera-components.json: verse and pre-chorus baseline'),
        (10198, 12213, 1.35, 'opening-camera-components.json: post-chorus and verse baseline'),
        (15005, 16303, 3.4, 'chorus2-solo-camera.json: solo 1 hold after handoff'),
        (16345, 17340, 1.35, 'pre2-post2-camera.json: post-chorus 2 hold after transition'),
        (23940, 24057, 512., 'human-held-camera.json: held vocal; camera remains tracked separately'),
        (31249, 31860, 11., 'pinch-camera.json: released pinch camera hold before held chords'),
    ]
    spans = []
    for first, stop, value, source in windows:
        if any(frame[4] != value for frame in score['frames'][first:stop]):
            raise ValueError(f'zoom differs in {first}:{stop}')
        spans.append({'first_frame': first, 'end_frame_exclusive': stop,
                      'start_seconds': first/60, 'end_seconds': stop/60,
                      'value': value, 'interpolation': 'constant',
                      'nodes': [{'time_seconds': first/60, 'value': value},
                                {'time_seconds': stop/60, 'value': value}],
                      'source_evidence': source})
    result = {'version': 1, 'reference_sha256': hashlib.sha256(score_bytes).hexdigest(),
              'fps': 60, 'parameter': 'camera_zoom', 'space': 'linear_zoom',
              'interval': 'half_open', 'spans': spans,
              'limitations': 'Source-backed fixed studio zoom holds only; omitted spans may contain signals, gates or other recoverable holds. Endpoints may be shared with transitions or tracking, whose behavior must remain separate when editing.'}
    output_path.write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    print(json.dumps({'spans': len(spans), 'frames': sum(b-a for a,b,_,_ in windows), 'max_error': 0.}))


if __name__ == '__main__':
    main()
