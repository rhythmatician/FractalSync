"""Independently verify captured deep-zoom boundary and adjacent knot jets."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import BPoly

DATA = Path(__file__).resolve().parents[2]/'docs/research/lateralus'


def main() -> None:
    score_bytes = (DATA/'choreography-snapshot.json').read_bytes()
    data = json.loads(Path(sys.argv[1]).read_bytes() if len(sys.argv)>1 else (DATA/'offline-join-nodes.json').read_bytes())
    assert data['reference_sha256'] == hashlib.sha256(score_bytes).hexdigest()
    assert data['fps'] == 60 and data['offline_fps'] == 30 and data['clip_frames'] == 1129
    assert len(data['fields']) == 10 and len(data['nodes']) == 2
    max_fit_error = max_sample_error = max_join_error = 0.
    for node,path in zip(data['nodes'],data['adjacent_paths']):
        samples=np.asarray(node['source_samples'])
        edge=0 if node['boundary']=='entry' else 6
        coefficients=np.polynomial.polynomial.polyfit(np.arange(7)-edge,samples,4)
        estimated=np.stack((samples[edge],coefficients[1]*30,2*coefficients[2]*900))
        estimated[1:,6:]=0
        estimated[1,6]=.018
        recorded=np.asarray([node['values'],node['first_derivative_per_second'],node['second_derivative_per_second_squared']])
        max_fit_error=max(max_fit_error,float(np.max(abs(estimated-recorded))))
        curve=BPoly.from_derivatives(path['times'],path['knot_jets'])
        boundary=node['song_seconds']
        for order in range(3):
            max_join_error=max(max_join_error,float(np.max(abs(curve(boundary,nu=order)-recorded[order]))))
        indices=np.arange(path['first_frame'],path['first_frame']+path['sampled_frames'])
        values=curve(indices/60)
        values[:,4]=np.exp(values[:,4]);values[:,9]=np.clip(values[:,9],0,1)
        max_sample_error=max(max_sample_error,float(np.max(abs(values-np.asarray(path['matched_export_samples'])))))
    assert max_fit_error < 5e-9, max_fit_error
    assert max_join_error < 5e-9, max_join_error
    assert max_sample_error < 5e-9, max_sample_error
    assert data['offline_renderer_constants']['css_palette'] == 0
    assert data['discrete_palette']['value'] == 0
    assert data['discrete_palette']['first_frame'] == round(479.25*60)
    assert data['discrete_palette']['end_frame_exclusive'] == round(523.*60)+1
    print(json.dumps({'fit_error':max_fit_error,'join_error':max_join_error,'sample_error':max_sample_error}))


if __name__ == '__main__':
    main()
