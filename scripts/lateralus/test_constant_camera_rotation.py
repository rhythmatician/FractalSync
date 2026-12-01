"""Independently verify sparse rotation hold nodes against approved frames."""

import hashlib
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[2]/'docs/research/lateralus'


def main() -> None:
    score_bytes = (DATA/'choreography-snapshot.json').read_bytes()
    score = json.loads(score_bytes)
    asset = json.loads((DATA/'constant-camera-rotation.json').read_bytes())
    assert asset['reference_sha256'] == hashlib.sha256(score_bytes).hexdigest()
    assert asset['fps'] == score['fps'] == 60 and asset['interval'] == 'half_open'
    count = 0
    for span in asset['spans']:
        first, stop = span['first_frame'], span['end_frame_exclusive']
        assert span['interpolation'] == 'constant'
        assert span['nodes'] == [{'time_seconds': first/60, 'value': span['value']},
                                 {'time_seconds': stop/60, 'value': span['value']}]
        assert 'dependency' in span
        for frame in score['frames'][first:stop]:
            assert frame[9] == span['value']
            count += 1
    print(json.dumps({'spans': len(asset['spans']), 'frames': count, 'max_error': 0.}))


if __name__ == '__main__':
    main()
