"""Quantify why historical offline nodes must not silently override live score."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def main() -> None:
    score_path, nodes_path, output_path = map(Path, sys.argv[1:4])
    score_bytes, node_bytes = score_path.read_bytes(), nodes_path.read_bytes()
    score, nodes = json.loads(score_bytes), json.loads(node_bytes)
    digest = hashlib.sha256(score_bytes).hexdigest()
    if nodes['reference_sha256'] != digest or score['fps'] != nodes['fps']:
        raise ValueError('score fingerprint or frame clock mismatch')
    fps = score['fps']
    columns = [0,1,2,3,4,9,5,6,7]
    frames = np.asarray(score['frames'],dtype=float)[:,columns]
    frames[:,4] = np.log(frames[:,4])
    comparisons=[]
    for node in nodes['nodes']:
        i=node['score_frame']
        value=frames[i].copy()
        expected=np.asarray(node['values'][:9])
        difference=value-expected
        for col, period in [(5,2*np.pi),(6,1.)]:
            difference[col]-=period*round(difference[col]/period)
        velocity=(frames[i+1]-frames[i-1])*fps/2
        acceleration=(frames[i+1]-2*frames[i]+frames[i-1])*fps*fps
        comparisons.append({'boundary':node['boundary'],'score_frame':i,
                            'value_delta_live_minus_offline':difference.tolist(),
                            'velocity_delta_live_minus_offline':(velocity-np.asarray(node['first_derivative_per_second'][:9])).tolist(),
                            'acceleration_delta_live_minus_offline':(acceleration-np.asarray(node['second_derivative_per_second_squared'][:9])).tolist()})
    out={'version':1,'reference_sha256':digest,'join_nodes_sha256':hashlib.sha256(node_bytes).hexdigest(),
         'fields':nodes['fields'][:9],'comparisons':comparisons,
         'method':'Central finite differences of adjacent live score samples; angle/phase VALUE differences normalized modulo period. These sampled derivatives are diagnostics, not proven continuous derivatives.',
         'limitations':'The live score has no offline_style field and its shader/render precision differs. This comparison is not a decoded-frame or perceptual match. Do not interpret near-equality as general renderer parity.'}
    output_path.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'boundaries':len(comparisons),'max_value_delta':[max(abs(x) for x in row['value_delta_live_minus_offline']) for row in comparisons]}))


if __name__ == '__main__':
    main()
