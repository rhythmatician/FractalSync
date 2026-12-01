"""Compare regenerated studio c values against the approved scene-by-scene score.

Usage: python check_seed_mapping_recovery.py APPROVED.json REGENERATED.json
The source inputs and original generator command are documented in
recovered-seed-mappings.md. This check does not validate other channels.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

if len(sys.argv) != 3:
    raise SystemExit(__doc__)
reference = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
regenerated = json.loads(Path(sys.argv[2]).read_text(encoding='utf-8'))
if reference['fps'] != regenerated['fps'] or len(reference['frames']) != len(regenerated['frames']):
    raise SystemExit('Mismatched score clock or frame count')
checks = {'Intro', 'Instrumental chorus', 'Verse 1', 'Pre-chorus 1',
          'Connected instrumental lead-in', 'Verse 2', 'Pre-chorus 2',
          'Connected lead-in to chorus 2', 'Chorus 2', 'Guitar solo 1',
          'Bridge hi-hats', 'Bridge guitar', 'Bridge vocals', 'Held chords'}
maximum = 0.0
for index, (start, name) in enumerate(reference['cues']):
    if name not in checks:
        continue
    end = (reference['cues'][index + 1][0] if index + 1 < len(reference['cues'])
           else len(reference['frames']) / reference['fps'])
    fps = reference['fps']
    errors = [math.hypot(a[0] - b[0], a[1] - b[1])
              for i, (a, b) in enumerate(zip(reference['frames'], regenerated['frames']))
              if start <= i / fps < end]
    if not errors:
        raise SystemExit(f'No samples in {name}')
    error = max(errors)
    maximum = max(maximum, error)
    print(f'{name}: {len(errors)} frames, max c error {error:.3g}')
    if error > 2e-12:
        raise SystemExit(f'Generator did not reproduce {name}')
print(f'All {len(checks)} scenes verified; max c error {maximum:.3g}')
