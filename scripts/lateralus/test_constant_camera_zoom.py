"""Verify sparse zoom hold nodes against the approved score."""

import hashlib
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[2]/'docs/research/lateralus'


def main() -> None:
    score_bytes = (DATA/'choreography-snapshot.json').read_bytes()
    score = json.loads(score_bytes)
    asset = json.loads((DATA/'constant-camera-zoom.json').read_bytes())
    assert asset['reference_sha256'] == hashlib.sha256(score_bytes).hexdigest()
    assert asset['fps'] == score['fps'] == 60 and asset['interval'] == 'half_open'
    count = 0
    last_stop = 0
    for span in asset['spans']:
        first, stop = span['first_frame'], span['end_frame_exclusive']
        assert last_stop <= first < stop
        last_stop = stop
        nodes = span['nodes']
        assert len(nodes) == 2 and span['interpolation'] == 'constant'
        assert nodes[0]['time_seconds'] == first/60 and nodes[1]['time_seconds'] == stop/60
        assert nodes[0]['value'] == nodes[1]['value'] == span['value']
        for frame in score['frames'][first:stop]:
            assert frame[4] == span['value']
            count += 1
    print(json.dumps({'spans': len(asset['spans']), 'frames': count, 'max_error': 0.}))


if __name__ == '__main__':
    main()
