"""Verify saved studio feature lanes against their five-column evidence file.

Usage: python check_historical_signals.py SIGNALS.json FIVE_COLUMN_BANDS.txt
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

if len(sys.argv) != 3:
    raise SystemExit(__doc__)
artifact = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
source = Path(sys.argv[2])
hash_hex = hashlib.sha256(source.read_bytes()).hexdigest()
bands = np.loadtxt(source)
if bands.ndim != 2 or bands.shape[1] != 5:
    raise SystemExit('Expected the five-column historical bands file')
for signal, col in zip(artifact['signals'], (3, 4)):
    if (signal['source_bands_sha256'] != hash_hex or signal['sample_rate_hz'] != 60
            or signal['start_seconds'] != 0
            or not np.array_equal(np.asarray(signal['values']), bands[:, col])):
        raise SystemExit(f"Mismatch for {signal['id']}")
    print(f"{signal['id']}: {len(signal['values'])} samples match {hash_hex}")
