"""Check the live/export boundary comparison and its identity bindings."""

import hashlib
import json
import math
from pathlib import Path

DATA = Path(__file__).resolve().parents[2]/'docs/research/lateralus'


def main() -> None:
    score_bytes=(DATA/'choreography-snapshot.json').read_bytes()
    node_bytes=(DATA/'offline-join-nodes.json').read_bytes()
    score,nodes=json.loads(score_bytes),json.loads(node_bytes)
    out=json.loads((DATA/'offline-live-boundary-assessment.json').read_bytes())
    assert out['reference_sha256']==hashlib.sha256(score_bytes).hexdigest()
    assert out['join_nodes_sha256']==hashlib.sha256(node_bytes).hexdigest()
    columns=[0,1,2,3,4,9,5,6,7]
    for node,comparison in zip(nodes['nodes'],out['comparisons']):
        i=node['score_frame']
        for j,col in enumerate(columns):
            value=score['frames'][i][col]
            if j==4:
                value=math.log(value)
            delta=value-node['values'][j]
            if j in (5,6):
                period=2*math.pi if j==5 else 1.
                delta-=period*round(delta/period)
            assert abs(delta-comparison['value_delta_live_minus_offline'][j])<1e-12
    print(json.dumps({'boundaries':len(out['comparisons']),'value_differences':'verified'}))


if __name__ == '__main__':
    main()
