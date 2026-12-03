"""Verify sparse phase hold nodes against their sources and approved score."""

import hashlib
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[2]/'docs/research/lateralus'


def main() -> None:
    score_bytes = (DATA/'choreography-snapshot.json').read_bytes()
    score = json.loads(score_bytes)
    asset = json.loads((DATA/'constant-palette-phase.json').read_bytes())
    assert asset['reference_sha256'] == hashlib.sha256(score_bytes).hexdigest()
    assert asset['fps'] == score['fps'] == 60 and asset['interval'] == 'half_open'
    count = 0
    for span in asset['spans']:
        blob = (DATA/span['source_file']).read_bytes()
        source = json.loads(blob)
        assert span['source_sha256'] == hashlib.sha256(blob).hexdigest()
        assert source['reference_sha256'] == asset['reference_sha256']
        source_first = source.get('first_frame', source.get('phase_first_frame'))
        first, end = span['first_frame'], span['end_frame_exclusive']
        assert span['interpolation'] == 'constant' and span['dependency']
        assert span['nodes'] == [{'time_seconds': first/60, 'value': span['value']},
                                 {'time_seconds': end/60, 'value': span['value']}]
        for i in range(first, end):
            assert score['frames'][i][5] == source['phase'][i-source_first] == span['value']
            count += 1
    print(json.dumps({'spans': len(asset['spans']), 'frames': count, 'max_error': 0.}))


if __name__ == '__main__':
    main()
