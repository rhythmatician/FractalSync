"""Independently verify saturation hold nodes against score and source."""

import hashlib
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[2]/'docs/research/lateralus'


def main() -> None:
    score_bytes = (DATA/'choreography-snapshot.json').read_bytes()
    source_bytes = (DATA/'saturation-components.json').read_bytes()
    score, source = json.loads(score_bytes), json.loads(source_bytes)
    asset = json.loads((DATA/'constant-saturation.json').read_bytes())
    assert asset['reference_sha256'] == hashlib.sha256(score_bytes).hexdigest()
    assert asset['source_sha256'] == hashlib.sha256(source_bytes).hexdigest()
    assert asset['fps'] == score['fps'] == source['fps'] == 60
    assert asset['interval'] == 'half_open'
    count = 0
    previous_end = 0
    for span in asset['spans']:
        first, end = span['first_frame'], span['end_frame_exclusive']
        assert previous_end <= first < end
        previous_end = end
        assert span['interpolation'] == 'constant'
        assert span['nodes'] == [{'time_seconds': first/60, 'value': span['value']},
                                 {'time_seconds': end/60, 'value': span['value']}]
        for i in range(first, end):
            assert score['frames'][i][6] == source['saturation'][i] == span['value']
            count += 1
    print(json.dumps({'spans': len(asset['spans']), 'frames': count, 'max_error': 0.}))


if __name__ == '__main__':
    main()
