"""Report brightness layer value/slope handoffs; song tags are not presumed cuts.

This is diagnostic: marked jumps can be authored or audio-driven. Inspect the
source and provenance before changing any decomposition. Usage: python
scripts/lateralus/audit_brightness_handoffs.py [ARTIFACT_DIRECTORY]
"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('docs/research/lateralus')
authored = {'baseline','opening_lift','entry','exit','bridge_build','pre_human','human_peak'}
artifacts = sorted((json.loads(p.read_text(encoding='utf-8')) for p in root.glob('choreography-*-brightness-components.json')),key=lambda x:x['start_seconds'])

def layer(a, index):
    base = sum(c['values'][index] for c in a['components'] if c['id'] in authored)
    drive = sum(c['values'][index] for c in a['components'] if c['id'] not in authored)
    return (base,drive,base+drive)

print('time  layer       value_jump  slope_before  slope_after  flag')
for previous,current in zip(artifacts,artifacts[1:]):
    if previous['sample_rate_hz'] != current['sample_rate_hz']:
        raise ValueError('Mixed sample rates')
    fps=previous['sample_rate_hz']
    left=layer(previous,-1); before=layer(previous,-2)
    right=layer(current,0); after=layer(current,1)
    for j,name in enumerate(('automation','drive','total')):
        jump=right[j]-left[j]; s0=(left[j]-before[j])*fps; s1=(after[j]-right[j])*fps
        flag='REVIEW' if abs(jump)>.02 or abs(s1-s0)>1 else ''
        print(f'{current["start_seconds"]:7.2f} {name:10s} {jump:+11.6f} {s0:+13.6f} {s1:+12.6f} {flag}')
