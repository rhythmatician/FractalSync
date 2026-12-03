"""Verify sparse palette steps against the approved score independently."""

from bisect import bisect_right
import hashlib
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[2]/'docs/research/lateralus'


def main() -> None:
    score_bytes = (DATA/'choreography-snapshot.json').read_bytes()
    source_bytes = (DATA/'palette-mode-components.json').read_bytes()
    score, source = json.loads(score_bytes), json.loads(source_bytes)
    asset = json.loads((DATA/'palette-mode-nodes.json').read_bytes())
    assert asset['reference_sha256'] == hashlib.sha256(score_bytes).hexdigest()
    assert asset['source_sha256'] == hashlib.sha256(source_bytes).hexdigest()
    assert asset['interpolation'] == 'step' and asset['fps'] == score['fps'] == 60
    nodes = asset['nodes']
    starts = [node['frame'] for node in nodes]
    assert starts[0] == 0 and starts == sorted(set(starts))
    assert all(node['time_seconds'] == node['frame']/60 for node in nodes)
    assert asset['end_frame_exclusive'] == len(score['frames'])
    for i, frame in enumerate(score['frames']):
        assert frame[8] == nodes[bisect_right(starts, i)-1]['value']
    assert len(source['intervals']) == len(nodes)
    print(json.dumps({'nodes': len(nodes), 'frames': len(score['frames']), 'mismatches': 0}))


if __name__ == '__main__':
    main()
